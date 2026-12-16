"""EZKL circuit-size benchmark: original vs simplified ONNX graphs. Usage: bench.py OUTDIR"""
import sys, os, json, time, types, asyncio, inspect
import numpy as np, onnx
from onnx import parser, numpy_helper, helper
import onnxruntime as ort
import ezkl

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
def W(name, shape, s=0.3): return numpy_helper.from_array((rng.standard_normal(shape)*s).astype(np.float32), name)
def M(body): return parser.parse_model(f'<ir_version: 8, opset_import: ["" : 13]> {body}')

def conv_net(roundtrip):
    mid = ("""t1 = Transpose<perm=[0,2,3,1]>(r1)
        t2 = Reshape(t1, S1)
        t3 = Reshape(t2, S2)
        t4 = Transpose<perm=[0,3,1,2]>(t3)""" if roundtrip else "t4 = Identity(r1)")
    m = M(f"""agraph (float[1,3,8,8] x) => (float[1,10] y) {{
        c1 = Conv<pads=[1,1,1,1],strides=[1,1],dilations=[1,1],kernel_shape=[3,3]>(x, W1, B1)
        r1 = Relu(c1)
        {mid}
        c2 = Conv<pads=[1,1,1,1],strides=[1,1],dilations=[1,1],kernel_shape=[3,3]>(t4, W2, B2)
        r2 = Relu(c2)
        f = Flatten(r2)
        y = Gemm(f, W3, B3)
    }}""")
    m.graph.initializer.extend([W("W1",(4,3,3,3)),W("B1",(4,),.1),W("W2",(4,4,3,3)),W("B2",(4,),.1),W("W3",(10,256),.1) if False else W("W3",(10,256),.1),W("B3",(10,),.1)])
    if roundtrip: m.graph.initializer.extend([numpy_helper.from_array(np.array([1,64,4],np.int64),"S1"),numpy_helper.from_array(np.array([1,8,8,4],np.int64),"S2")])
    # Gemm needs transB
    for n in m.graph.node:
        if n.op_type=="Gemm": n.attribute.append(helper.make_attribute("transB",1))
    if not roundtrip:
        # drop the Identity (what a simplifier would do)
        ids=[n for n in m.graph.node if n.op_type=="Identity"][0]
        for n in m.graph.node:
            for i,v in enumerate(n.input):
                if v==ids.output[0]: n.input[i]=ids.input[0]
        m.graph.node.remove(ids)
    return m
# Note: Gemm weight is built after parse; use RNG consistently via fixed seed per call
def conv_net_pair():
    global rng
    rng = np.random.default_rng(1); a = conv_net(True)
    rng = np.random.default_rng(1); b = conv_net(False)
    return a, b

def bn_pair():
    rng = np.random.default_rng(2)
    w = (rng.standard_normal((4,3,3,3))*.3).astype(np.float32); b=(rng.standard_normal(4)*.1).astype(np.float32)
    g=(rng.uniform(.5,1.5,4)).astype(np.float32); be=(rng.standard_normal(4)*.1).astype(np.float32)
    mu=(rng.standard_normal(4)*.1).astype(np.float32); var=rng.uniform(.5,1.5,4).astype(np.float32)
    fc=(rng.standard_normal((10,256))*.1).astype(np.float32); fb=(rng.standard_normal(10)*.1).astype(np.float32)
    def add(m, inits):
        m.graph.initializer.extend([numpy_helper.from_array(v,k) for k,v in inits.items()])
        for n in m.graph.node:
            if n.op_type=="Gemm": n.attribute.append(helper.make_attribute("transB",1))
        return m
    unf = add(M("""g (float[1,3,8,8] x) => (float[1,10] y) {
        c = Conv<pads=[1,1,1,1],strides=[1,1],dilations=[1,1],kernel_shape=[3,3]>(x, W, B)
        bn = BatchNormalization<epsilon=1e-5>(c, G, BE, MU, V)
        r = Relu(bn)
        f = Flatten(r)
        y = Gemm(f, FC, FB)
    }"""), dict(W=w,B=b,G=g,BE=be,MU=mu,V=var,FC=fc,FB=fb))
    s = g/np.sqrt(var+1e-5)
    fol = add(M("""g (float[1,3,8,8] x) => (float[1,10] y) {
        c = Conv<pads=[1,1,1,1],strides=[1,1],dilations=[1,1],kernel_shape=[3,3]>(x, W, B)
        r = Relu(c)
        f = Flatten(r)
        y = Gemm(f, FC, FB)
    }"""), dict(W=(w*s[:,None,None,None]).astype(np.float32),B=((b-mu)*s+be).astype(np.float32),FC=fc,FB=fb))
    return unf, fol

def mlp_pair():
    rng = np.random.default_rng(3)
    d = {k:(rng.standard_normal(s)*.3).astype(np.float32) for k,s in dict(W1=(16,8),B1=(16,),W2=(4,16),B2=(4,),DW=(16,8),DB=(16,),DW2=(4,16)).items()}
    def build(dead):
        extra = """d1 = Gemm<transB=1>(x, DW, DB)
        d2 = Relu(d1)
        d3 = Gemm<transB=1>(d2, DW2)""" if dead else ""
        m = M(f"""g (float[1,8] x) => (float[1,4] y) {{
        h = Gemm<transB=1>(x, W1, B1)
        a = Relu(h)
        y = Gemm<transB=1>(a, W2, B2)
        {extra}
        }}""")
        keys = ["W1","B1","W2","B2"] + (["DW","DB","DW2"] if dead else [])
        m.graph.initializer.extend([numpy_helper.from_array(d[k],k) for k in keys])
        return m
    return build(True), build(False)

def mlp_view_pair():
    # MLP with Reshape/Transpose-heavy wiring (no layout round trip removed by arithmetic): extra pure-wiring chain
    rng = np.random.default_rng(4)
    W1=(rng.standard_normal((16,8))*.3).astype(np.float32); B1=(rng.standard_normal(16)*.1).astype(np.float32)
    def build(wire):
        mid = """r0 = Reshape(h, SA)
        t0 = Transpose<perm=[1,0]>(r0)
        t1 = Transpose<perm=[1,0]>(t0)
        a = Reshape(t1, SB)""" if wire else "a = Identity(h)"
        m = M(f"""g (float[1,8] x) => (float[1,16] y) {{
        h = Gemm<transB=1>(x, W1, B1)
        {mid.replace('a = Identity(h)','a = Identity(h)')}
        y = Relu(a)
        }}""")
        m.graph.initializer.extend([numpy_helper.from_array(W1,"W1"),numpy_helper.from_array(B1,"B1")])
        if wire: m.graph.initializer.extend([numpy_helper.from_array(np.array([16,1],np.int64),"SA"),numpy_helper.from_array(np.array([1,16],np.int64),"SB")])
        if not wire:
            idn=[n for n in m.graph.node if n.op_type=="Identity"][0]
            for n in m.graph.node:
                for i,v in enumerate(n.input):
                    if v==idn.output[0]: n.input[i]=idn.input[0]
            m.graph.node.remove(idn)
        return m
    return build(True), build(False)

def ort_run(m, x):
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {m.graph.input[0].name: x})[0]

def maybe(r):
    return asyncio.run(r) if inspect.isawaitable(r) else r

def run_ezkl(tag, m, x, prove=True):
    d = os.path.join(OUT, tag); os.makedirs(d, exist_ok=True)
    P = lambda n: os.path.join(d, n)
    onnx.checker.check_model(m); onnx.save(m, P("model.onnx"))
    json.dump(dict(input_data=[x.reshape(-1).tolist()]), open(P("input.json"),"w"))
    ra = ezkl.PyRunArgs(); ra.input_visibility="private"; ra.param_visibility="fixed"; ra.output_visibility="public"
    ra.logrows = 17  # default; calibrate adjusts
    r = {"tag": tag, "nodes": len(m.graph.node)}
    maybe(ezkl.gen_settings(P("model.onnx"), P("settings.json"), py_run_args=ra))
    maybe(ezkl.calibrate_settings(P("input.json"), P("model.onnx"), P("settings.json"), "resources"))
    maybe(ezkl.compile_circuit(P("model.onnx"), P("model.compiled"), P("settings.json")))
    s = json.load(open(P("settings.json")))
    rs = s["run_args"]; ms = s["model_instance_shapes"]
    r.update(logrows=rs["logrows"], scale=rs["input_scale"], num_rows=s["num_rows"], total_assignments=s["total_assignments"],
             total_const_size=s["total_const_size"], num_inner_cols=rs["num_inner_cols"], dynamic_lookup=s.get("dynamic_lookup_params"),
             required_lookups=s["required_lookups"], model_out_scale=s["model_output_scales"], num_cols=s.get("num_cols") )
    maybe(ezkl.gen_srs(P("kzg.srs"), rs["logrows"]))
    t=time.time(); maybe(ezkl.gen_witness(P("input.json"), P("model.compiled"), P("witness.json"))); r["witness_s"]=time.time()-t
    wit = json.load(open(P("witness.json"))); r["witness_out"]=wit["pretty_elements"]["rescaled_outputs"][0][:4]
    t=time.time(); maybe(ezkl.setup(P("model.compiled"), P("vk.key"), P("pk.key"), P("kzg.srs"))); r["setup_s"]=time.time()-t
    r["pk_bytes"]=os.path.getsize(P("pk.key"))
    if prove:
        t=time.time(); maybe(ezkl.prove(P("witness.json"), P("model.compiled"), P("pk.key"), P("proof.json"), P("kzg.srs"))); r["prove_s"]=time.time()-t
        r["proof_bytes"]=os.path.getsize(P("proof.json"))
        r["verified"]=bool(maybe(ezkl.verify(P("proof.json"), P("settings.json"), P("vk.key"), P("kzg.srs"))))
    return r

if __name__=="__main__":
    results=[]
    x = rng.standard_normal((1,3,8,8)).astype(np.float32); x8 = rng.standard_normal((1,8)).astype(np.float32)
    pairs = {"a_convnet": (*conv_net_pair(), x), "c_bn": (*bn_pair(), x), "d_dead": (*mlp_pair(), x8), "e_wire": (*mlp_view_pair(), x8)}
    only = sys.argv[2:] 
    for k,(orig,simp,xx) in pairs.items():
        if only and k not in only: continue
        print(k, "ort max|diff| orig vs simp:", float(np.abs(ort_run(orig,xx)-ort_run(simp,xx)).max()), flush=True)
        for tag,m in ((k+"_orig",orig),(k+"_simp",simp)):
            try: r=run_ezkl(tag,m,xx)
            except Exception as e: r={"tag":tag,"error":repr(e)}
            print(json.dumps(r), flush=True); results.append(r)
    json.dump(results, open(os.path.join(OUT,"results.json"),"w"), indent=1)
