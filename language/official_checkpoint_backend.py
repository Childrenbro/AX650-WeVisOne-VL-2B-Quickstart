"""Native backend adapters for persistent shared ParamInfo and assembled programs.

All graph compilation and AX model packaging remain in the installed backend.
The packaging adapter returns already assembled programs without re-scheduling.
"""

import copy, hashlib, json, pickle, dataclasses
from pathlib import Path
from axnn.yasched.llm_builder import llm_utils as u
from axnn.yasched.sched_common import SchedResult


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pool_summary(pool):
    allocations = {str(k): vars(v) for k, v in pool.param_allocs.items()}
    record = dict(
        key=pool.key,
        length=len(pool.params),
        sha256=digest(pool.params),
        allocations=allocations,
        dyn_params=list(pool.dyn_params),
    )
    record["state_sha256"] = digest(
        json.dumps(record, sort_keys=True, separators=(",", ":"), default=str).encode()
    )
    return record


def io_shell(graph):
    g = copy.copy(graph)
    g.inputs = sorted(graph.inputs)
    g.outputs = sorted(graph.outputs)
    g.tensors = {n: copy.deepcopy(graph.tensors[n]) for n in g.inputs + g.outputs}
    g.ops = []
    g.constants = {}
    g.ddr_tensor = set(g.tensors)
    g.rtv_tensor = set()
    return g


def compile_with_pool(graphs, name, pool):
    native = u.test_onepass.test_onepass_ir
    called = []

    def invoke(env, graphs, backend, cfg, param_info=None):
        if param_info is not None:
            assert not param_info.params, "Unexpected nonempty native parameter pool"
        called.append(True)
        return native(env, graphs, backend, cfg, param_info=pool)

    u.test_onepass.test_onepass_ir = invoke
    try:
        result = u.compile_graphs(graphs, name, u.backend.BACKEND.AX650, ld_param_opt=False)
    finally:
        u.test_onepass.test_onepass_ir = native
    assert called, "Native ParamInfo injection was not used"
    return result


def capture_assembled(graphs, result, name, folder):
    native = u.backend.get_backend
    assembled = {}
    options = []

    class Backend:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, n):
            return getattr(self.inner, n)

        def assemble_model(self, model, opt):
            value = self.inner.assemble_model(model, opt)
            assembled[model.name] = value
            options.append(vars(opt))
            return value

    u.backend.get_backend = lambda kind: Backend(native(kind))
    try:
        u.construct_axmodel(graphs, result, name, Path(folder), u.backend.BACKEND.AX650)
    finally:
        u.backend.get_backend = native
    assert len(assembled) == len(result.batch_models)
    by_group = {key: assembled[model.name] for key, model in result.batch_models.items()}
    return by_group, options


def package_assembled(graphs, assembled, name, folder, shared_params=None):
    # The native exporter sorts port names; shape lists must follow that same order.
    # This matters when a range crosses L9/L10 (lexical and numeric order differ).
    graphs = {key: io_shell(graph) for key, graph in graphs.items()}
    native = u.backend.get_backend

    class Backend:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, n):
            return getattr(self.inner, n)

        def assemble_model(self, model, opt):
            assert isinstance(model, u.AssembledModel)
            return model

    if shared_params is not None:
        for model in assembled.values():
            model.buffers["params"] = shared_params
            spec = model.addr_space_specs.get("params")
            if spec is not None and getattr(spec, "size", None) is not None:
                spec.size = len(shared_params)
            if "params" in model.io_specs:
                assert model.io_specs["params"].offset == 0
                model.io_specs["params"].size = len(shared_params)
    result = SchedResult(
        batch_models=assembled,
        buffers={"params": shared_params} if shared_params is not None else {},
        buffer_ratio=1.0,
    )
    u.backend.get_backend = lambda kind: Backend(native(kind))
    try:
        u.construct_axmodel(graphs, result, name, Path(folder), u.backend.BACKEND.AX650)
    finally:
        u.backend.get_backend = native
