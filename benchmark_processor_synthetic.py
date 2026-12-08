"""Forward-only Njord M2M benchmark. Run from the Njord repository root."""
import argparse
import json
import os
import statistics
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['serial', 'distributed'], required=True)
    p.add_argument('--graph-dir', type=Path)
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--num-nodes', type=int, default=10000)
    p.add_argument('--partition', type=Path)
    p.add_argument('--hidden-dim', type=int, default=128)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--hidden-layers', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--iterations', type=int, default=100)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--aggr', choices=['sum', 'mean'], default='sum')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--check', action='store_true', help='Compare local outputs with full graph on CPU before timing')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if min(a.hidden_dim, a.layers, a.batch_size, a.iterations) < 1 or min(a.warmup, a.hidden_layers) < 0:
        p.error('Invalid dimensions or iteration counts')
    if a.synthetic == (a.graph_dir is not None):
        p.error('Choose exactly one of --synthetic or --graph-dir')
    if a.num_nodes < 8:
        p.error('--num-nodes must be at least 8')
    if a.mode == 'distributed' and a.partition is None and not a.synthetic:
        p.error('--partition is required in distributed mode')
    import numpy as np
    import torch
    import torch.distributed as dist
    from neural_lam.interaction_net import InteractionNet
    if not a.synthetic:
        from njord_partitioning.io import read_graph, fingerprint
    if a.mode == "distributed":
        from njord_partitioning.core import build_relation_plans, validate_owners
    distributed = a.mode == 'distributed'
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    rank = int(os.environ.get('RANK', '0')) if distributed else 0
    world = int(os.environ.get('WORLD_SIZE', '1')) if distributed else 1
    if distributed and world < 2:
        p.error('Use torchrun with at least two processes')
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0')) if distributed else 0)
    torch.cuda.set_device(device)
    if distributed:
        # Bind this rank to its GPU so barrier() and NCCL don't have to guess.
        dist.init_process_group('nccl', device_id=device)
    try:
        with torch.inference_mode():
            if a.synthetic:
                n = a.num_nodes
                src = np.tile(np.arange(n, dtype=np.int64), 4)
                dst = np.concatenate([(np.arange(n) + offset) % n for offset in (1, -1, 2, n // 2)])
                edges = np.stack((src, dst))
            else:
                topology = read_graph(a.graph_dir)
                if any(k.startswith('mesh_') and k != 'mesh_0' for k in topology.counts):
                    raise ValueError('Use a non-hierarchical GraphCast graph')
                n = topology.counts['mesh_0']
                edges = topology.relations['m2m_0'][2]
            e = edges.shape[1]
            edge_index = torch.from_numpy(edges).long()
            torch.manual_seed(a.seed)
            full = torch.nn.ModuleList([InteractionNet(edge_index, a.hidden_dim, hidden_layers=a.hidden_layers, num_rec=n, aggr=a.aggr) for _ in range(a.layers)]).eval()
            gen = torch.Generator().manual_seed(a.seed + 1)
            nodes = torch.randn(a.batch_size, n, a.hidden_dim, generator=gen)
            attrs = torch.randn(a.batch_size, e, a.hidden_dim, generator=gen)
            def run(layers, x, y):
                for layer in layers:
                    x, y = layer(x, x, y)
                return x, y
            check_error = None
            if distributed:
                from neural_lam.distributed_interaction import DistributedInteractionLayer, make_local_interaction_net
                if a.synthetic:
                    if world > n:
                        raise ValueError('More ranks than nodes')
                    owner = np.arange(n, dtype=np.int64) * world // n
                else:
                    artifact = torch.load(a.partition, map_location='cpu', weights_only=True)
                    graph_hash = fingerprint(a.graph_dir)
                    if artifact.get('graph_fingerprint') != graph_hash:
                        raise ValueError('owners.pt graph_fingerprint does not match graph fingerprint (or is absent)')
                    if artifact.get('partition_count') != world:
                        raise ValueError('Partition count does not match launched GPU count')
                    owners = validate_owners(topology, {k: v.numpy() for k,v in artifact['node_owner'].items()}, world)
                    owner = owners['mesh_0']
                if set(owner.tolist()) != set(range(world)):
                    raise ValueError('Mesh ownership must cover every launched rank')
                plan = build_relation_plans(edges, owner, owner, world)[rank]
                if not len(plan["owned_edge_ids"]):
                    raise ValueError("Benchmark requires nonempty edge partitions")
                ni = torch.as_tensor(plan['owned_node_ids'])
                ei = torch.as_tensor(plan['owned_edge_ids'])
                layers = torch.nn.ModuleList()
                for original in full:
                    local = make_local_interaction_net(plan, a.hidden_dim, hidden_layers=a.hidden_layers, aggr=a.aggr)
                    local.load_state_dict(original.state_dict())
                    layers.append(DistributedInteractionLayer(local, plan))
                if a.check:
                    ref_n, ref_e = run(full, nodes, attrs)
                    ref_n, ref_e = ref_n.index_select(-2, ni).to(device), ref_e.index_select(-2, ei).to(device)
                nodes, attrs = nodes.index_select(-2, ni), attrs.index_select(-2, ei)
                del full
                halo_bytes = sum(len(v) for v in plan['send_ids_by_peer'].values()) * a.batch_size * a.hidden_dim * 4 * a.layers
            else:
                layers = full
                halo_bytes = 0
            layers = layers.to(device).eval()
            nodes, attrs = nodes.to(device), attrs.to(device)
            if distributed:
                dist.barrier()  # initialize NCCL before sparse P2P
            if distributed and a.check:
                got_n, got_e = run(layers, nodes, attrs)
                ok = torch.tensor(int(torch.allclose(got_n, ref_n, atol=1e-3, rtol=1e-3) and torch.allclose(got_e, ref_e, atol=1e-3, rtol=1e-3)), device=device)
                err = torch.maximum((got_n-ref_n).abs().max(), (got_e-ref_e).abs().max())
                dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                dist.all_reduce(err, op=dist.ReduceOp.MAX)
                check_error = err.item()
                if not ok.item():
                    raise RuntimeError(f'Numerical check failed: max absolute error {check_error}')
                del got_n, got_e, ref_n, ref_e, err, ok
            for _ in range(a.warmup):
                run(layers, nodes, attrs)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            times = []
            for _ in range(a.iterations):
                if distributed:
                    dist.barrier()
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                run(layers, nodes, attrs)
                torch.cuda.synchronize(device)
                times.append((time.perf_counter()-start)*1000)
            peak = torch.cuda.max_memory_allocated(device) / 2**20
            timings = torch.tensor(times, device=device, dtype=torch.float64)
            memory = torch.tensor(peak, device=device)
            traffic = torch.tensor(halo_bytes, device=device, dtype=torch.int64)
            if distributed:
                dist.all_reduce(timings, op=dist.ReduceOp.MAX)
                dist.all_reduce(memory, op=dist.ReduceOp.MAX)
                dist.all_reduce(traffic, op=dist.ReduceOp.SUM)
            if rank == 0:
                ts = timings.tolist()
                result = dict(graph="synthetic" if a.synthetic else str(a.graph_dir), mode=a.mode, gpus=world, gpu=torch.cuda.get_device_name(device), nodes=n, edges=e, hidden_dim=a.hidden_dim, layers=a.layers, hidden_layers=a.hidden_layers, batch_size=a.batch_size, aggr=a.aggr, seed=a.seed, warmup=a.warmup, iterations=a.iterations, mean_ms=statistics.mean(ts), median_ms=statistics.median(ts), p95_ms=float(np.percentile(ts,95)), max_peak_allocated_mib=memory.item(), total_halo_payload_bytes_per_forward=traffic.item(), check_max_abs_error=check_error, samples_ms=ts)
                print(json.dumps(result, indent=2))
                if a.output:
                    a.output.parent.mkdir(parents=True, exist_ok=True)
                    a.output.write_text(json.dumps(result, indent=2)+'\n')
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
