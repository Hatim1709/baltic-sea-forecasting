"""AdamW with its moments split over the ranks of a launch (ZeRO stage 1).

Graph-parallel training keeps the same weights on every rank of a launch:
``reduce_instance_gradients`` sums the gradients over all ranks, so every
rank then holds the same gradient and runs the same AdamW update on its own
copy of the two moments m and v, 8 bytes per parameter. ``ShardedAdamW``
keeps only a 1/N slice of m and v on each of the N ranks and replaces the
gradient all-reduce by its two halves:

1. the gradients are summed with a **reduce-scatter**: rank r receives the
   summed gradient of its slice only;
2. rank r runs AdamW on its slice of the weights, m and v;
3. an **all-gather** of the updated weights gives every rank all weights.

A ring all-reduce is a reduce-scatter followed by an all-gather, so the
bytes sent are those of today's gradient all-reduce. Weights and gradients
stay whole on every rank; m and v take 8/N bytes per parameter instead of 8.

Layout. The parameters of each param group are packed, in order, into flat
buckets of at most ``bucket_bytes`` (whole tensors, one device and dtype per
bucket), as ``sum_parameter_gradients`` does. Each bucket is padded to a
multiple of N and rank r owns the r-th of its N equal slices, which may cut
a tensor anywhere. This is exact for AdamW because its update is elementwise
(one ``step`` per tensor, scalar hyperparameters per group). The update of
each owned piece is computed by ``torch.optim.adamw.adamw``, the function
``torch.optim.AdamW.step`` calls, with the same arguments, so each element
sees the same arithmetic as in the replicated optimizer. Optimizers that act
on whole matrices (Muon, SOAP) cannot be split this way.

Semantics kept from ``torch.optim.AdamW`` with ``sum_parameter_gradients``:

* a parameter without a gradient on any rank is skipped (no decay, no
  moment update, no ``step``); with a gradient on some rank only, the others
  contribute zeros;
* the summed gradient is multiplied by ``gradient_scale`` (``1/G`` for ``G``
  graph-parallel instances, set by ``GraphParallelInstances``);
* ``max_grad_norm`` clips the summed gradient to a global L2 norm as
  ``torch.nn.utils.clip_grad_norm_`` does, with the norm formed from the
  slices by one scalar all-reduce. Lightning's own clipping must be off: it
  runs before ``step`` and would see each rank's unreduced gradient.

``step`` sums the gradients itself: do not call ``sum_parameter_gradients``
or ``reduce_instance_gradients`` as well. Afterwards every ``parameter.grad``
is ``None``: a rank never holds the summed gradient of the whole model.

ZeRO stage 2 (``reduce_in_backward=True``). Stage 1 still holds every
gradient whole on every rank until ``step``, that is through the whole
backward pass, where the memory peak lies. With ``reduce_in_backward`` a
hook on each parameter (``register_post_accumulate_grad_hook``) counts its
gradient accumulations; once every member of a bucket has received its
expected number, the bucket is reduce-scattered at once into this rank's
slice, which is added to a per-bucket accumulator, and the whole gradients
of the bucket are released. A rank then holds at most the accumulators
(4/N bytes per parameter) and the gradients of the buckets still being
filled. ``step`` reduce-scatters whatever is left and updates as stage 1.

Exactness does not depend on when a bucket is reduced: the summed gradient
is linear in the per-rank gradients, so reducing a part early and the rest
later gives the same sum (up to the order of floating-point additions).
Autograd sums all uses of a parameter within one backward pass before it
accumulates, so a hook fires once per pass (non-reentrant checkpointing
included). The expected count is 1 in the first update and afterwards the
largest count of the previous update: 0 for a parameter that no rank used,
so it no longer holds its bucket back. A parameter accumulated more often
than expected (reentrant checkpointing, several backward passes before a
step) is simply reduced again.

What stage 2 requires: every rank must run the same backward graph, so
that the hooks fire, and the reduce-scatters are issued, in the same order
on all ranks (true for graph-parallel ranks, which run the same model on
different rows). ``step`` checks afterwards that all ranks counted the same
accumulations and raises otherwise; a mismatch may also hang the launch
first. Between ``backward`` and ``step`` ``parameter.grad`` is ``None`` for
reduced buckets: code that reads gradients there (norm logging, Lightning's
clipping) sees nothing. ``zero_grad`` discards the accumulators as it
discards gradients.

Checkpoints. ``state_dict`` has exactly the format of ``torch.optim.AdamW``
(whole tensors, on the CPU), independent of N: a checkpoint written with N
ranks loads with any other N and into the replicated ``torch.optim.AdamW``,
and vice versa. Writing it is a collective: ``consolidate_state_dict`` on
all ranks first (Lightning's ``Strategy.optimizer_state`` does that and then
calls ``state_dict`` on rank zero only), as for PyTorch's
``ZeroRedundancyOptimizer``. An optimizer that has taken no step and loaded
no state returns its empty state dict without a collective.
"""

# Standard library
from dataclasses import dataclass, field
from functools import partial
from typing import List, Optional

# Third-party
import torch
import torch.distributed as dist
from torch.optim.adamw import adamw as _adamw
from torch.optim.optimizer import _get_scalar_dtype

_MOMENTS = ("exp_avg", "exp_avg_sq")


@dataclass
class _Piece:
    """The part of parameter ``index`` that lies in this rank's slice."""

    index: int
    start: int  # first element within the flattened parameter
    offset: int  # first element within the rank's slice of the bucket
    length: int


@dataclass
class _Bucket:
    group: int
    device: torch.device
    dtype: torch.dtype
    members: List[tuple] = field(default_factory=list)  # (index, offset, n)
    size: int = 0
    padded: int = 0
    shard: int = 0
    pieces: List[_Piece] = field(default_factory=list)
    moments: Optional[dict] = None  # name -> tensor of ``shard`` elements


def _adamw_defaults(**options):
    """The defaults ``torch.optim.AdamW`` stores, so param groups match."""
    probe = torch.optim.AdamW([torch.zeros(1)], **options)
    return dict(probe.defaults)


class ShardedAdamW(torch.optim.Optimizer):
    """``torch.optim.AdamW`` whose moments are split over the ranks.

    Parameters as ``torch.optim.AdamW`` (``amsgrad``, ``fused`` and
    ``capturable`` are not supported), plus:

    group : process group, default ``None`` (the whole launch)
        The ranks over which gradients are summed and moments split. All of
        them must hold the same weights.
    gradient_scale : float
        Factor applied to the summed gradients.
    max_grad_norm : float or None
        Clip the summed gradient to this global L2 norm.
    bucket_bytes : int
        Largest bucket; each bucket is one reduce-scatter and one all-gather.
    reduce_in_backward : bool
        ZeRO stage 2: reduce-scatter each bucket during backward as soon as
        its gradients are complete (see the module docstring).
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-2,
        *,
        foreach=None,
        maximize=False,
        group=None,
        gradient_scale=1.0,
        max_grad_norm=None,
        bucket_bytes=64 * 2**20,
        reduce_in_backward=False,
    ):
        defaults = _adamw_defaults(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            foreach=foreach,
            maximize=maximize,
        )
        super().__init__(params, defaults)
        if bucket_bytes <= 0:
            raise ValueError("bucket_bytes must be positive")
        self.group = group
        self.gradient_scale = float(gradient_scale)
        self.max_grad_norm = max_grad_norm
        self.bucket_bytes = int(bucket_bytes)
        self._parameters = [
            parameter
            for param_group in self.param_groups
            for parameter in param_group["params"]
        ]
        scalar = _get_scalar_dtype()
        self._steps = [
            torch.tensor(0.0, dtype=scalar) for _ in self._parameters
        ]
        self._stateful = set()  # parameters with AdamW state
        self._buckets = None  # built at first use: needs the group's size
        self._consolidated = None
        # ZeRO stage 2: counts and accumulators of the current update.
        self.reduce_in_backward = bool(reduce_in_backward)
        self._hooks = []
        self._expected = [1] * len(self._parameters)
        self._fired = [0] * len(self._parameters)  # this backward pass
        self._observed = [0] * len(self._parameters)  # most in one pass
        self._dirty = None  # bucket -> holds unreduced gradients
        self._accumulators = {}  # bucket -> summed slice of this update
        self._callback_queued = False
        if self.reduce_in_backward:
            for index, parameter in enumerate(self._parameters):
                self._hook(index, parameter)

    # Layout -----------------------------------------------------------------

    def _ranks(self):
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(self.group), dist.get_world_size(self.group)
        if self.group is not None:
            raise RuntimeError("A process group needs torch.distributed")
        return 0, 1

    def _layout(self):
        if self._buckets is not None:
            return self._buckets
        rank, size = self._ranks()
        self._rank, self._size = rank, size
        buckets, index = [], 0
        for number, param_group in enumerate(self.param_groups):
            open_buckets = {}
            for parameter in param_group["params"]:
                key = (parameter.device, parameter.dtype)
                bucket = open_buckets.get(key)
                if bucket is None or (
                    bucket.members
                    and (bucket.size + parameter.numel())
                    * parameter.element_size()
                    > self.bucket_bytes
                ):
                    bucket = _Bucket(number, parameter.device, parameter.dtype)
                    open_buckets[key] = bucket
                    buckets.append(bucket)
                bucket.members.append((index, bucket.size, parameter.numel()))
                bucket.size += parameter.numel()
                index += 1
        for bucket in buckets:
            bucket.padded = -(-bucket.size // size) * size
            bucket.shard = bucket.padded // size
            low, high = rank * bucket.shard, (rank + 1) * bucket.shard
            for member, offset, numel in bucket.members:
                first, last = max(offset, low), min(offset + numel, high)
                if first < last:
                    bucket.pieces.append(
                        _Piece(member, first - offset, first - low, last - first)
                    )
        self._buckets = buckets
        self._bucket_of = {}
        for number, bucket in enumerate(buckets):
            for member, _, _ in bucket.members:
                self._bucket_of[member] = number
        self._dirty = [False] * len(buckets)
        return buckets

    def _moments(self, bucket):
        if bucket.moments is None:
            bucket.moments = {
                name: torch.zeros(
                    bucket.shard, device=bucket.device, dtype=bucket.dtype
                )
                for name in _MOMENTS
            }
        return bucket.moments

    def _flat(self, parameter):
        return parameter.detach().reshape(-1)

    # Collectives ------------------------------------------------------------

    def _reduce_scatter(self, output, flat):
        if self._size == 1:
            output.copy_(flat)
        else:
            dist.reduce_scatter_tensor(
                output, flat, op=dist.ReduceOp.SUM, group=self.group
            )

    def _all_gather(self, output, shard):
        if self._size == 1:
            output.copy_(shard)
        else:
            dist.all_gather_into_tensor(output, shard, group=self.group)

    def _reduce_bucket(self, number):
        """Reduce-scatter the gradients of bucket ``number`` and release them.

        Returns this rank's slice of the summed (unscaled) gradient. A member
        without a gradient contributes zeros.
        """
        bucket = self._buckets[number]
        parameters = self._parameters
        pieces = []
        for member, _, numel in bucket.members:
            gradient = parameters[member].grad
            pieces.append(
                torch.zeros(numel, device=bucket.device, dtype=bucket.dtype)
                if gradient is None
                else gradient.detach().reshape(-1)
            )
        if bucket.padded > bucket.size:
            pieces.append(
                torch.zeros(
                    bucket.padded - bucket.size,
                    device=bucket.device,
                    dtype=bucket.dtype,
                )
            )
        flat = torch.cat(pieces)
        del pieces
        for member, _, _ in bucket.members:
            parameters[member].grad = None
        shard = torch.empty(bucket.shard, device=bucket.device, dtype=bucket.dtype)
        self._reduce_scatter(shard, flat)
        return shard

    def _agree(self, values, op):
        tensor = torch.tensor(
            values, device=self._parameters[0].device, dtype=torch.int64
        )
        if self._size > 1:
            dist.all_reduce(tensor, op=op, group=self.group)
        return tensor.tolist()

    def _reduce_all(self):
        """Stage 1: reduce every bucket now, from the whole gradients."""
        buckets = self._buckets
        parameters = self._parameters
        flags = self._agree(
            [int(parameter.grad is not None) for parameter in parameters],
            dist.ReduceOp.SUM,
        )
        flags = [bool(flag) for flag in flags]
        gradients = {}
        for number, bucket in enumerate(buckets):
            if any(flags[member] for member, _, _ in bucket.members):
                gradients[number] = self._reduce_bucket(number)
        return flags, gradients

    # Stage 2: reduction during backward -------------------------------------

    def _hook(self, index, parameter):
        if parameter.requires_grad:
            self._hooks.append(
                parameter.register_post_accumulate_grad_hook(
                    partial(self._on_gradient, index)
                )
            )

    @torch.no_grad()
    def _on_gradient(self, index, parameter):
        """A gradient was accumulated into parameter ``index``."""
        buckets = self._layout()
        if not self._callback_queued:
            # Runs once when this backward pass ends (as DDP does).
            torch.autograd.Variable._execution_engine.queue_callback(
                self._end_backward
            )
            self._callback_queued = True
        self._fired[index] += 1
        number = self._bucket_of[index]
        self._dirty[number] = True
        if all(
            self._fired[member] >= self._expected[member]
            for member, _, _ in buckets[number].members
        ):
            self._accumulate(number)

    def _accumulate(self, number):
        shard = self._reduce_bucket(number)
        previous = self._accumulators.get(number)
        if previous is None:
            self._accumulators[number] = shard
        else:
            previous.add_(shard)
        self._dirty[number] = False

    def _end_backward(self):
        for index, count in enumerate(self._fired):
            if count > self._observed[index]:
                self._observed[index] = count
            self._fired[index] = 0
        self._callback_queued = False

    @torch.no_grad()
    def _finish_reduction(self):
        """Stage 2: reduce what backward left, check the counts, learn them."""
        buckets = self._buckets
        count = len(self._parameters)
        if self._callback_queued:  # step inside backward: not expected
            self._end_backward()
        totals = self._agree(
            self._observed + [int(dirty) for dirty in self._dirty],
            dist.ReduceOp.SUM,
        )
        largest = self._agree(
            self._observed, dist.ReduceOp.MAX
        )
        differing = [
            index
            for index in range(count)
            if totals[index] != largest[index] * self._size
        ]
        if differing:
            raise RuntimeError(
                "ZeRO-2 (reduce_in_backward): the ranks accumulated the "
                f"gradients of {len(differing)} parameters (first: index "
                f"{differing[0]}) a different number of times in one "
                "backward pass, so their reduce-scatters did not pair up. "
                "All ranks must run the same backward graph; use ZeRO-1."
            )
        for number in range(len(buckets)):
            if totals[count + number]:
                self._accumulate(number)
        flags = [bool(total) for total in totals[:count]]
        gradients = {
            number: shard
            for number, shard in self._accumulators.items()
            if any(flags[member] for member, _, _ in buckets[number].members)
        }
        # Next update: reduce each bucket once its members have received as
        # many accumulations as in this one.
        self._expected = list(largest)
        self._reset_reduction()
        return flags, gradients

    def _reset_reduction(self):
        self._accumulators = {}
        self._observed = [0] * len(self._parameters)
        self._fired = [0] * len(self._parameters)
        if self._dirty is not None:
            self._dirty = [False] * len(self._dirty)

    def zero_grad(self, set_to_none=True):
        """Discard gradients, and with stage 2 the slices already reduced."""
        super().zero_grad(set_to_none=set_to_none)
        if self.reduce_in_backward:
            self._reset_reduction()

    # Update -----------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._consolidated = None
        buckets = self._layout()
        parameters = self._parameters
        if not parameters:
            return loss

        # 1. Summed gradient of this rank's slice of every bucket.
        if self.reduce_in_backward:
            flags, gradients = self._finish_reduction()
        else:
            flags, gradients = self._reduce_all()
        for shard in gradients.values():
            if self.gradient_scale != 1.0:
                shard.mul_(self.gradient_scale)

        # 2. Clip to the global norm of the summed gradient.
        if self.max_grad_norm is not None and gradients:
            self._clip(gradients)

        # 3. AdamW on this rank's slices, then all-gather the weights.
        slices = {}
        for number in gradients:
            bucket = buckets[number]
            weights = torch.zeros(
                bucket.shard, device=bucket.device, dtype=bucket.dtype
            )
            for piece in bucket.pieces:
                weights[piece.offset : piece.offset + piece.length].copy_(
                    self._flat(parameters[piece.index])[
                        piece.start : piece.start + piece.length
                    ]
                )
            slices[number] = weights
        for number, param_group in enumerate(self.param_groups):
            lists = ([], [], [], [], [])
            for bucket_number, bucket in enumerate(buckets):
                if bucket.group != number or bucket_number not in gradients:
                    continue
                moments = self._moments(bucket)
                for piece in bucket.pieces:
                    if not flags[piece.index]:
                        continue
                    window = slice(piece.offset, piece.offset + piece.length)
                    lists[0].append(slices[bucket_number][window])
                    lists[1].append(gradients[bucket_number][window])
                    lists[2].append(moments["exp_avg"][window])
                    lists[3].append(moments["exp_avg_sq"][window])
                    # AdamW increments the step it is given; every rank keeps
                    # the step of every parameter, so it gets a copy.
                    lists[4].append(self._steps[piece.index].clone())
            if lists[0]:
                beta1, beta2 = param_group["betas"]
                _adamw(
                    lists[0],
                    lists[1],
                    lists[2],
                    lists[3],
                    [],
                    lists[4],
                    amsgrad=False,
                    beta1=beta1,
                    beta2=beta2,
                    lr=param_group["lr"],
                    weight_decay=param_group["weight_decay"],
                    eps=param_group["eps"],
                    maximize=param_group["maximize"],
                    foreach=param_group["foreach"],
                    capturable=False,
                    differentiable=False,
                    fused=None,
                    grad_scale=None,
                    found_inf=None,
                    has_complex=False,
                )
        for index, flag in enumerate(flags):
            if flag:
                self._steps[index] += 1
                self._stateful.add(index)
        del gradients
        for number, weights in slices.items():
            bucket = buckets[number]
            whole = torch.empty(
                bucket.padded, device=bucket.device, dtype=bucket.dtype
            )
            self._all_gather(whole, weights)
            for member, offset, numel in bucket.members:
                parameter = parameters[member]
                parameter.copy_(whole[offset : offset + numel].view_as(parameter))
        return loss

    def _clip(self, gradients):
        """``clip_grad_norm_`` of the summed gradient, from the slices."""
        squares = [
            torch.linalg.vector_norm(shard, 2).pow(2)
            for shard in gradients.values()
        ]
        total = torch.stack(squares).sum()
        if self._size > 1:
            dist.all_reduce(total, op=dist.ReduceOp.SUM, group=self.group)
        total = total.sqrt()
        coefficient = torch.clamp(
            self.max_grad_norm / (total + 1e-6), max=1.0
        )
        for shard in gradients.values():
            shard.mul_(coefficient.to(shard.dtype))

    def _check_group(self, group):
        for key in ("amsgrad", "capturable", "fused", "differentiable"):
            if group.get(key):
                raise ValueError(f"ShardedAdamW does not support {key}=True")

    def add_param_group(self, param_group):
        if getattr(self, "_buckets", None) is not None:
            raise RuntimeError("Add parameter groups before the first step")
        super().add_param_group(param_group)
        self._check_group(self.param_groups[-1])
        if hasattr(self, "_parameters"):
            first = len(self._parameters)
            added = self.param_groups[-1]["params"]
            self._parameters.extend(added)
            self._steps.extend(
                torch.tensor(0.0, dtype=_get_scalar_dtype()) for _ in added
            )
            self._expected.extend([1] * len(added))
            self._fired.extend([0] * len(added))
            self._observed.extend([0] * len(added))
            if self.reduce_in_backward:
                for offset, parameter in enumerate(added):
                    self._hook(first + offset, parameter)

    # Checkpoints ------------------------------------------------------------

    def _packed_groups(self):
        groups, index = [], 0
        for param_group in self.param_groups:
            packed = {k: v for k, v in param_group.items() if k != "params"}
            count = len(param_group["params"])
            packed["params"] = list(range(index, index + count))
            index += count
            groups.append(packed)
        return groups

    @torch.no_grad()
    def consolidate_state_dict(self, to=0):
        """Collect the whole state on rank ``to``; call it on every rank."""
        if not self._stateful:
            self._consolidated = None
            return
        buckets = self._layout()
        keep = self._rank == to
        state = {}
        if keep:
            for index in sorted(self._stateful):
                state[index] = {"step": self._steps[index].clone()}
        for bucket in buckets:
            moments = self._moments(bucket)
            for name in _MOMENTS:
                whole = torch.empty(
                    bucket.padded, device=bucket.device, dtype=bucket.dtype
                )
                self._all_gather(whole, moments[name])
                if not keep:
                    continue
                for member, offset, numel in bucket.members:
                    if member in state:
                        state[member][name] = (
                            whole[offset : offset + numel]
                            .view_as(self._parameters[member])
                            .to("cpu", copy=True)
                        )
        self._consolidated = (
            {"state": state, "param_groups": self._packed_groups()}
            if keep
            else None
        )

    def state_dict(self):
        if not self._stateful:
            return {"state": {}, "param_groups": self._packed_groups()}
        if self._consolidated is None:
            raise RuntimeError(
                "ShardedAdamW holds a slice of the state on each rank: call "
                "consolidate_state_dict() on all ranks first, then "
                "state_dict() on the rank it was collected on"
            )
        return {
            "state": self._consolidated["state"],
            "param_groups": self._packed_groups(),
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        """Load the format of ``state_dict`` / ``torch.optim.AdamW``.

        Every rank passes the whole state and keeps its slice.
        """
        groups = state_dict["param_groups"]
        if len(groups) != len(self.param_groups):
            raise ValueError("Loaded state has another number of groups")
        for ours, saved in zip(self.param_groups, groups):
            if len(ours["params"]) != len(saved["params"]):
                raise ValueError(
                    "Loaded state has another number of parameters in a group"
                )
        position_of = {
            id(parameter): index
            for index, parameter in enumerate(self._parameters)
        }
        mapping = {}
        for ours, saved in zip(self.param_groups, groups):
            for parameter, saved_index in zip(ours["params"], saved["params"]):
                mapping[saved_index] = position_of[id(parameter)]
        for ours, saved in zip(self.param_groups, groups):
            parameters = ours["params"]
            ours.clear()
            ours.update({k: v for k, v in saved.items() if k != "params"})
            ours["params"] = parameters
            self._check_group(ours)
        state = {}
        for saved_index, values in state_dict["state"].items():
            index = mapping[int(saved_index)]
            if "max_exp_avg_sq" in values:
                raise ValueError("ShardedAdamW does not support amsgrad")
            numel = self._parameters[index].numel()
            for name in _MOMENTS:
                if values[name].numel() != numel:
                    raise ValueError(
                        f"State {name} of parameter {index} has "
                        f"{values[name].numel()} elements, the parameter "
                        f"{numel}"
                    )
            state[index] = values
        buckets = self._layout()
        scalar = _get_scalar_dtype()
        for index in range(len(self._parameters)):
            step = state[index]["step"] if index in state else 0.0
            self._steps[index] = torch.tensor(float(step), dtype=scalar)
        self._stateful = set(state)
        for bucket in buckets:
            bucket.moments = None
            moments = self._moments(bucket)
            for piece in bucket.pieces:
                if piece.index not in state:
                    continue
                for name in _MOMENTS:
                    source = state[piece.index][name].reshape(-1)[
                        piece.start : piece.start + piece.length
                    ]
                    moments[name][
                        piece.offset : piece.offset + piece.length
                    ].copy_(source)
        self._consolidated = None
