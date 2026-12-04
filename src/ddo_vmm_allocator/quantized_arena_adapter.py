"""Experimental FP8 bindings on the existing native component arena route.

No new residency planner, transfers, dequantization or forward implementation.
Initial scope: complete immutable CPU sources, per-row E4M3/BF16, unique weight
owners and a single native compute stream. Requires a separately approved CUDA
gate before model use. Do not combine with execution-auxiliary ownership.
"""

from collections.abc import MutableMapping
from dataclasses import dataclass

import torch

from .component_arena_adapter import (ComponentArenaAdapter, _component_lifetime_store_kwargs,  # noqa: F401
                                      _record_component_lifetime_charge, discover_component_layout)
from .model_arena_adapter import ModelArenaWeightStore
from .quantized_owners import _capture_float8_component_owners_cpu
from .quantized_payload import _supported_backend
from .source_cache import _run_cleanup_preserving_error
from .tensor_owners import TensorOwnerGroup


class _LivePayloadTable(MutableMapping):
    """Bindings resolve directly to the unchanged backend wrapper's payloads.

    Existing slot/fallback hooks assign `.data` on these plain physical tensors.
    The table itself owns no loader or resident cache. Metadata never changes.
    """

    def __init__(self, module, key, names):
        self.module, self.key, self.names = module, key, tuple(names)

    def __getitem__(self, key):
        if key not in self.names:
            raise KeyError(key)
        return getattr(self.module._parameters[self.key], key)

    def __setitem__(self, key, value):
        old = self[key]
        if value.shape != old.shape or value.dtype != old.dtype or value.device != old.device:
            raise ValueError("Physical payload replacement must preserve geometry and device")
        setattr(self.module._parameters[self.key], key, value.detach())

    def __delitem__(self, key):
        raise RuntimeError("Managed payloads cannot be deleted")

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)


@dataclass
class _PreparedComposite:
    logical_group: object
    holder: object
    physical_groups: tuple


def discover_float8_component_layout(root, file_slices, *, buffer_limit_bytes=1024**2,
                                     module_pattern=".*", unit_level="block"):
    """Expand physical geometry before CUDA operations; no model mutation."""
    cls = _supported_backend()
    if not isinstance(root, torch.nn.Module) or any(module.training for module in root.modules()):
        raise ValueError("FP8 native attachment requires an eval component")
    owner_groups = _capture_float8_component_owners_cpu(root)
    groups, composites, seen = [], [], set()
    for path, module in root.named_modules(remove_duplicate=False):
        if torch.nn.utils.parametrize.is_parametrized(module):
            raise ValueError("Parametrized native owners are unsupported")
        for key, tensor in module._parameters.items():
            if tensor is None or id(tensor) in seen:
                continue
            if type(tensor) is cls:
                logical = owner_groups[id(tensor)]
                if len(logical.owners) != 1:
                    raise ValueError("Initial native FP8 gate requires a unique logical weight owner")
                owner, owner_key, owner_names = logical.owners[0]
                owner_path = owner_names[0].rsplit(".", 1)[0] if "." in owner_names[0] else ""
                holder = torch.nn.Module()
                # Do not register the real execution module as a holder child.
                object.__setattr__(holder, "_ddo_execution_module", owner)
                physical = []
                for item in logical.weight_spec.payloads:
                    value = getattr(tensor, item.name)
                    holder.register_parameter(item.name, torch.nn.Parameter(value, requires_grad=False))
                    label = f"{owner_path}.{owner_key}_{item.name}" if owner_path else f"{owner_key}_{item.name}"
                    group = TensorOwnerGroup(holder._parameters[item.name], "parameter",
                                             ((holder, item.name, (label,)),))
                    if file_slices is None or file_slices.lookup(value) is None:
                        raise ValueError("Every FP8 payload requires an immutable source descriptor")
                    physical.append(group)
                    groups.append(group)
                composites.append(_PreparedComposite(logical, holder, tuple(physical)))
            elif type(tensor) is torch.nn.Parameter:
                groups.append(owner_groups[id(tensor)])
            else:
                raise ValueError("Unsupported native tensor subclass")
            seen.add(id(tensor))
    for path, module in root.named_modules(remove_duplicate=False):
        for key, tensor in module._buffers.items():
            if tensor is None or id(tensor) in seen:
                continue
            if type(tensor) is not torch.Tensor:
                raise ValueError("Unsupported native buffer subclass")
            groups.append(owner_groups[id(tensor)])
            seen.add(id(tensor))
    if not composites:
        raise ValueError("Explicit FP8 attachment requires at least one supported FP8 weight")
    layout = discover_component_layout(root, file_slices, buffer_limit_bytes=buffer_limit_bytes,
                                       _prepared_groups=tuple(groups),
                                       _component_lifetime_root_limit_bytes=buffer_limit_bytes,
                                       nested_units=False,
                                       module_pattern=module_pattern, unit_level=unit_level)
    return layout, tuple(composites)


class Float8ComponentArenaAdapter(ComponentArenaAdapter):
    """Reuse native fault, slots, fallback, and component completion fencing."""

    def __init__(self, store, composites):
        super().__init__(store)
        self._composites = composites
        self._composites_published = False

    def _finish_composite_publication(self):
        if self._composites_published:
            return
        for item in self._composites:
            logical = item.logical_group
            # Keep rollback/event ownership visible if publication fails midway.
            if logical not in self._ownership_groups:
                self._ownership_groups += (logical,)
            payloads = {spec.name: item.holder._parameters[spec.name].detach()
                        for spec in logical.weight_spec.payloads}
            logical.publish_payload_views(payloads)
            owner, key, _ = logical.owners[0]
            item.holder._parameters = _LivePayloadTable(owner, key, payloads)
            self._ownership_groups = tuple(group for group in self._ownership_groups
                                           if group not in item.physical_groups)
            # The logical wrapper and native bindings now own both physical
            # views. Do not retain a second physical-group publication owner.
            for group in item.physical_groups:
                group._published = None
                group.state = "delegated_to_composite"
        self._composites_published = True

    def _register_execution_unit(self, state):
        self._finish_composite_publication()
        state.guard_reentry = True
        state.composite_payload_ownership = True
        return super()._register_execution_unit(state)

    def close(self):
        super().close()  # Fences and closes component-lifetime state.
        self._composites = ()


def attach_float8_component_parameters(root, library, *, component_buffer_limit_bytes=1024**2,
                                       module_pattern=".*", unit_level="block", **store_kwargs):
    """Explicit experimental native API; no automatic default-route selection."""
    if not store_kwargs.get("native_transport_slot_size_bytes"):
        raise ValueError("FP8 ownership requires existing native immutable file transport")
    layout, composites = discover_float8_component_layout(
        root, store_kwargs.get("file_slices"), buffer_limit_bytes=component_buffer_limit_bytes,
        module_pattern=module_pattern, unit_level=unit_level)
    adjusted_kwargs, lifetime_charge = _component_lifetime_store_kwargs(layout, library, store_kwargs)
    store = ModelArenaWeightStore(library, payload_bytes=layout.payload_bytes, **adjusted_kwargs)
    adapter = Float8ComponentArenaAdapter(store, composites)
    try:
        report = adapter.attach_component(layout)
        return _record_component_lifetime_charge(
            adapter, layout, report, lifetime_charge, store_kwargs.get("resident_budget_bytes"),
            adjusted_kwargs["resident_budget_bytes"]), store
    except BaseException as error:
        def cleanup():
            adapter.close()
            store.close()
        _run_cleanup_preserving_error(cleanup, "FP8 component attachment cleanup", error)
        error.quantized_adapter = adapter
        raise
