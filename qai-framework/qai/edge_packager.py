"""
qai.edge_packager — create self-contained deployment packages for edge devices.

Packages a trained model + minimal runtime into a single directory or
zip file that can be deployed to edge devices (Raspberry Pi, Jetson, etc.)
without installing the full qai framework.

Usage:
    import qai
    m = qai.build(technique="neural_network", epochs=3)
    m.train(X, y)
    qai.package_for_edge(m, "edge_deploy.zip", target="raspberry-pi")
"""
from __future__ import annotations
import os, json, shutil, zipfile, tempfile
from typing import Any, Dict, List, Optional
import numpy as np


# Minimum dependencies for each target
_TARGET_DEPS = {
    "raspberry-pi": {
        "python": ">=3.9",
        "packages": ["numpy", "onnxruntime"],
        "notes": "ARM32/ARM64. Use ONNX format for inference (no torch needed).",
    },
    "jetson": {
        "python": ">=3.9",
        "packages": ["numpy", "torch", "onnxruntime"],
        "notes": "NVIDIA Jetson. Supports torch + CUDA. Use TensorRT for max speed.",
    },
    "generic": {
        "python": ">=3.9",
        "packages": ["numpy", "onnxruntime"],
        "notes": "Any Linux device. ONNX format for inference.",
    },
}


def package_for_edge(
    model: Any,
    output: str,
    target: str = "generic",
    format: str = "onnx",
    include_example: bool = True,
    sample_input: Optional[np.ndarray] = None,
) -> str:
    """Create a self-contained deployment package for an edge device.

    Args:
        model: a trained qai.Model
        output: output path (directory or .zip)
        target: "raspberry-pi", "jetson", or "generic"
        format: "onnx" (recommended) or "qmodel"
        include_example: if True, include a runnable example script
        sample_input: optional sample input for the example script

    Returns:
        Path to the created package.
    """
    if target not in _TARGET_DEPS:
        raise ValueError(
            f"[WHAT] Unknown edge target {target!r}\n"
            f"[WHY] Supported targets: {list(_TARGET_DEPS.keys())}\n"
            f"[FIX] Use one of the supported targets"
        )

    target_info = _TARGET_DEPS[target]
    tech = getattr(model, "technique", None)
    technique_name = getattr(tech, "name", "unknown") if tech else "unknown"

    # Create temp directory for the package
    tmpdir = tempfile.mkdtemp(prefix="qai_edge_")
    try:
        # 1. Export the model
        if format == "onnx":
            model_file = os.path.join(tmpdir, "model.onnx")
            try:
                import qai
                qai.export(model, model_file, format="onnx")
            except Exception:
                # Fallback: save as .qmodel
                model_file = os.path.join(tmpdir, "model.qmodel")
                model.save(model_file)
                format = "qmodel"
        else:
            model_file = os.path.join(tmpdir, "model.qmodel")
            model.save(model_file)

        # 2. Write requirements.txt
        reqs_path = os.path.join(tmpdir, "requirements.txt")
        with open(reqs_path, "w") as f:
            for pkg in target_info["packages"]:
                f.write(f"{pkg}\n")

        # 3. Write README
        readme_path = os.path.join(tmpdir, "README.md")
        with open(readme_path, "w") as f:
            f.write(f"# Edge Deployment Package\n\n")
            f.write(f"**Model:** {technique_name}\n")
            f.write(f"**Target:** {target}\n")
            f.write(f"**Format:** {format}\n\n")
            f.write(f"## Installation\n\n")
            f.write(f"```bash\npip install -r requirements.txt\n```\n\n")
            f.write(f"## Usage\n\n")
            if format == "onnx":
                f.write(f"```python\nfrom onnxruntime import InferenceSession\n")
                f.write(f"import numpy as np\n\n")
                f.write(f"session = InferenceSession('model.onnx')\n")
                f.write(f"input_name = session.get_inputs()[0].name\n")
                f.write(f"X = np.array([[...]], dtype=np.float32)\n")
                f.write(f"output = session.run(None, {{input_name: X}})\n")
                f.write(f"print(output)\n```\n")
            else:
                f.write(f"```python\nimport qai\n")
                f.write(f"bundle = qai.load_bundle('model.qmodel')\n")
                f.write(f"pred = bundle.model.predict([[...]])\n")
                f.write(f"print(pred)\n```\n")
            f.write(f"\n## Notes\n\n{target_info['notes']}\n")

        # 4. Write example script
        if include_example:
            example_path = os.path.join(tmpdir, "example.py")
            with open(example_path, "w") as f:
                if format == "onnx":
                    f.write("import numpy as np\n")
                    f.write("from onnxruntime import InferenceSession\n\n")
                    f.write("session = InferenceSession('model.onnx')\n")
                    f.write("input_name = session.get_inputs()[0].name\n")
                    if sample_input is not None:
                        sample_str = repr(np.asarray(sample_input, dtype=np.float32)[:1].tolist())
                        f.write(f"X = np.array({sample_str}, dtype=np.float32)\n")
                    else:
                        f.write("X = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)\n")
                    f.write("output = session.run(None, {input_name: X})\n")
                    f.write("print(f'Prediction: {output}')\n")
                else:
                    f.write("import qai\n\n")
                    f.write("bundle = qai.load_bundle('model.qmodel')\n")
                    f.write("pred = bundle.model.predict([[0.0, 0.0, 0.0, 0.0]])\n")
                    f.write(f"print(f'Prediction: {{pred}}')\n")

        # 5. Write manifest
        manifest = {
            "model_technique": technique_name,
            "target": target,
            "format": format,
            "model_file": os.path.basename(model_file),
            "requirements": target_info["packages"],
            "python_version": target_info["python"],
            "notes": target_info["notes"],
            "created_by": f"qai {getattr(__import__('qai'), '__version__', '?')}",
        }
        with open(os.path.join(tmpdir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

        # 6. Package as zip or directory
        if output.endswith(".zip"):
            with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zf:
                for root, dirs, files in os.walk(tmpdir):
                    for file in files:
                        file_path = os.path.join(root, file)
                        arcname = os.path.relpath(file_path, tmpdir)
                        zf.write(file_path, arcname)
            return output
        else:
            if os.path.exists(output):
                shutil.rmtree(output)
            shutil.copytree(tmpdir, output)
            return output

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


__all__ = ["package_for_edge"]
