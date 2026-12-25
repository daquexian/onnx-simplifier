"""Regenerate this directory with FITQ's own converter package, on CPU.

    git clone https://github.com/Morrowmake/fitq && git -C fitq checkout a8bc31d
    pip install numpy torch safetensors
    python generate.py path/to/fitq

The tests do not run this; they only read what it wrote.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CODES = "0p5 0p75 1 1p25 1p5 1p75 2 2p5 3 3p5 4 4p5 5 5p5 6".split()
ROWS, COLS = 32, 128


def random_states(choice, batch, n_values, rng):
    """Encoder states of random symbols: any tail-biting ring is a valid stream."""
    symbol_bits = getattr(choice.pm, "kS_c", None) or choice.kS
    fine_bits = getattr(choice.pm, "f_bits", 0) or 0
    shape = (*batch, n_values // choice.V)
    symbols = torch.randint(0, 1 << symbol_bits, shape, generator=rng)
    states = torch.zeros_like(symbols)
    for i in range(math.ceil(choice.L / symbol_bits)):
        states |= symbols.roll(i, -1) << (symbol_bits * i)
    states &= (1 << choice.L) - 1
    if fine_bits:
        for lane in range(4):
            fine = torch.randint(0, 1 << fine_bits, shape, generator=rng)
            states |= fine << (32 + 4 * lane)
    return states


def main(fitq_checkout):
    sys.path[:0] = [fitq_checkout, str(Path(fitq_checkout) / "reader2")]
    import fitq_read
    from fitq.convert.a8 import a8_matmul_hilo, quantize_activation_a8
    from fitq.convert.drafter import rounded
    from fitq.format import container, reader
    from fitq.format.codes import CodeChoice, set_snapshot
    from fitq.format.hadamard import Rotations
    from fitq.format.records import (
        ExactTensor,
        PackedTensor,
        Plain8Tensor,
        SignVector,
    )
    from fitq.format.tables import TableRowsTensor, int8_rows, packed_row_kind

    torch.set_num_threads(1)  # the encoder takes tiny steps; threads slow it down
    set_snapshot("2.0")
    rng = torch.Generator().manual_seed(0)
    records, matrices = [], []

    # Weights quantized by FITQ's trellis encoder.
    original = torch.randn(ROWS, COLS, generator=rng) * 0.05
    for code in ("fq4", "fq5", "fq6"):
        name = f"model.layers.0.encoded_{code}.weight"
        choice = CodeChoice(code, effort="keep64", snapshot="2.0", starts=1)
        records += rounded(
            name,
            original,
            code,
            Rotations(0, "cpu", 128, None),
            0,
            choice=choice,
            fp32_scales=True,
        )
        matrices.append(name)

    # Every code and storage kind, with random contents.
    for code in [*CODES, "plain8"]:
        name = f"model.layers.1.random_{code}.weight"
        common = dict(
            name=name,
            layer=1,
            shape=(ROWS, COLS),
            s_row=torch.rand(ROWS, generator=rng) * 0.2 + 0.003,
            sign_in=f"L1.in.{code}",
            rot_in=COLS,
            out_neg=torch.randint(0, 2, (ROWS,), generator=rng).bool(),
            rot_out=ROWS,
        )
        if code == "plain8":
            u8 = torch.randint(1, 256, (ROWS, COLS), generator=rng).to(torch.uint8)
            records.append(Plain8Tensor(u8=u8, **common))
        else:
            choice = CodeChoice("fq" + code, snapshot="2.0")
            states = random_states(choice, (ROWS // 16, COLS // 16), 256, rng)
            records.append(
                PackedTensor(code=choice.describe(), states=states, **common)
            )
            tail = 64
            rows = 4
            pieces = [random_states(choice, (rows,), n, rng) for n in (256, tail)]
            records.append(
                TableRowsTensor(
                    f"table_{code}.weight",
                    packed_row_kind(choice.bits_per_weight),
                    (rows, 256 + tail),
                    (torch.rand(rows, generator=rng) + 0.01).half(),
                    torch.cat(pieces, -1),
                    code=choice.describe(),
                )
            )
        signs = torch.randint(0, 2, (COLS,), generator=rng).bool()
        records.append(SignVector(common["sign_in"], signs, COLS))
        matrices.append(name)
    records.append(int8_rows("table_int8.weight", torch.randn(8, 40, generator=rng))[0])
    records.append(ExactTensor("norm.weight", torch.randn(9, generator=rng).bfloat16()))

    names = container.Names("model.layers.", "mlp.experts", "embed", "lm_head.weight")
    for old in HERE.glob("*.safetensors*"):
        old.unlink()
    (HERE / container.MANIFEST_NAME).unlink(missing_ok=True)
    container.write(
        HERE / container.MANIFEST_NAME,
        records,
        dict(
            partial=None,
            snapshot="2.0",
            a8_block_size=128,
            names=names.as_dict(),
            model=dict(model_type="llama", config_sha256="0" * 64),
        ),
        spool_dir=HERE.parent,
    )

    # What FITQ's reference reader decodes, and what its A8 scheme computes.
    reference = fitq_read.FitqFile(str(HERE))
    digests = {}
    for name, record in reference.tensors.items():
        if record["kind"] != "signs":
            weight = reference.decode(name)[2].astype("<f4")
            digests[name] = hashlib.sha256(weight.tobytes()).hexdigest()
    text = json.dumps(digests, indent=1, sort_keys=True)
    (HERE / "expected.json").write_text(text + "\n")

    checkpoint = reader.load(HERE)
    arrays = {"original": original.numpy()}
    for name in matrices:
        fields = checkpoint.packed(name)
        rotation = reader.rht_from_signs(
            COLS, fields["rot_in"], fields["in_signs"], "cpu"
        )
        # An activation next to a rounding tie may round either way.
        while True:
            x = torch.randn(3, COLS, generator=rng)
            a, scale = quantize_activation_a8(x, rotation, block_size=128)
            steps = rotation.fwd(x) / scale.reshape(-1, 1)
            if ((steps - steps.floor() - 0.5).abs() > 1e-4).all():
                break
        y = a8_matmul_hilo(a, checkpoint.rotated(name), None, scale, block_size=128)
        if fields["rot_out"] > 1:
            out = reader.rht_from_signs(
                ROWS, fields["rot_out"], fields["out_signs"], "cpu"
            )
            y = out.inv(y)
        arrays[f"{name}.x"], arrays[f"{name}.y"] = x.numpy(), y.float().numpy()
    np.savez_compressed(HERE / "expected.npz", **arrays)


if __name__ == "__main__":
    main(sys.argv[1])
