"""Run from the repository root in Pulsar2 7.0."""

import os

os.environ["FLOAT_MATMUL_USE_CONV_EU"] = "1"
import sys, subprocess, pickle, dataclasses
from pathlib import Path
from argparse import Namespace
from functools import partial

keys = ["decode"] + [f"prefill_{i}" for i in range(10)]
work = Path("work/language")
models = Path("models")


def save(path, obj):
    temp = path.with_suffix(".part")
    with temp.open("wb") as f:
        pickle.dump(obj, f, protocol=5)
    temp.replace(path)


def load(path):
    with path.open("rb") as f:
        return pickle.load(f)


def source(layer):
    from axnn.yasched.llm_config import qwen3_vl_text as q

    args = Namespace(
        input_path="weights",
        model_config="",
        model_type="qwen3_vl_text",
        max_context=2048,
        hidden_state_type="bf16",
        weight_type="s8",
    )
    cfg = dataclasses.replace(q.CfgLoader(args).get_cfg(), max_kv_cache_len=2047)
    al = q.ModelAttrsLoader(u.WeightLoader(args.input_path), cfg)
    if layer == "post":
        dest = work / "post"
        dest.mkdir(exist_ok=True)
        builder = partial(
            q.build_post_layer, m_type="BF16", post_weight_type="s8", al=al, cfg=cfg, topk=0
        )
        u.dump_post_layer(dest, builder, args.model_type, u.backend.BACKEND.AX650)
        (path,) = dest.glob("*.axmodel")
        path.replace(models / "post.axmodel")
        return

    class Done(Exception):
        pass

    def capture(graphs, *args, **kwargs):
        assert list(graphs) == keys
        for key, g in graphs.items():
            save(work / f"{layer}_{key}.pkl", g)
        raise Done

    u.compile_graphs = capture
    try:
        u.dump_layers(
            N=128,
            totalN=2048,
            target=work,
            build_llama_layer=partial(q.build_layer, m_type="BF16", w_dtype="S8", al=al, cfg=cfg),
            model_type=args.model_type,
            be_type=u.backend.BACKEND.AX650,
            last_kv_cache_len=list(range(128, 1280, 128)),
            layer_num=int(layer),
        )
    except Done:
        return
    raise RuntimeError("Pulsar2 did not provide the layer graphs")


def group(block, index):
    from ports import rename
    from official_graph_merge import connect
    from official_checkpoint_backend import (
        compile_with_pool,
        io_shell,
        capture_assembled,
        package_assembled,
    )

    name = f"qwen3_vl_text_l{block * 7}_l{block * 7 + 6}_together"
    root = work / str(block)
    dest = root / str(index)
    dest.mkdir(parents=True, exist_ok=True)
    if index == len(keys):
        graphs, programs = {}, {}
        for i, key in enumerate(keys):
            graphs[key], programs[(key, 1)] = load(root / str(i) / "program.pkl")
        params = bytes(load(root / str(index - 1) / "pool.pkl").params)
        target = (models / f"language_{block}.axmodel").resolve()
        os.chdir(dest)
        package_assembled(graphs, programs, name, Path.cwd(), shared_params=params)
        Path(name + ".axmodel").replace(target)
        return
    key = keys[index]
    layers = {}
    suffix = f"_{index}"
    for layer in range(7 * block, 7 * block + 7):
        g = load(work / f"{layer}_{key}.pkl")
        if index:
            g = rename(
                g, {n: n.removesuffix(suffix) for n in g.inputs + g.outputs if n.endswith(suffix)}
            )
        layers[layer] = g
    g = connect(layers, deepstack=True, rne_verified=True, rne_impl="fast")
    del layers
    if index:
        g = rename(g, {n: n + suffix for n in g.inputs + g.outputs})
    pool = u.test_onepass.ParamInfo() if not index else load(root / str(index - 1) / "pool.pkl")
    result = compile_with_pool({key: g}, name, pool)
    shell = io_shell(g)
    del g
    save(dest / "pool.pkl", pool)
    os.chdir(dest)
    assembled, _ = capture_assembled({key: shell}, result, name, Path.cwd())
    program = assembled[(key, 1)]
    program.buffers = {k: v for k, v in program.buffers.items() if k != "params"}
    save(Path("program.pkl"), (shell, program))
    Path(name + ".axmodel").unlink(missing_ok=True)


def run(*args):
    print("language", *args, flush=True)
    subprocess.run([sys.executable, "-u", __file__, *map(str, args)], check=True)


if __name__ == "__main__":
    models.mkdir(exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        from axnn.yasched.llm_builder import llm_utils as u

        if len(sys.argv) == 2:
            source(sys.argv[1])
        else:
            group(*map(int, sys.argv[1:]))
    else:
        for b in range(4):
            if (models / f"language_{b}.axmodel").exists():
                continue
            for layer in range(7 * b, 7 * b + 7):
                if not all((work / f"{layer}_{k}.pkl").exists() for k in keys):
                    run(layer)
            for i in range(len(keys)):
                if not (work / str(b) / str(i) / "program.pkl").exists():
                    run(b, i)
            run(b, len(keys))
            for layer in range(7 * b, 7 * b + 7):
                for k in keys:
                    (work / f"{layer}_{k}.pkl").unlink()
        if not (models / "post.axmodel").exists():
            run("post")
