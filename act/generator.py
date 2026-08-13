"""Backend code generator for ACT compiler

This module provides the main interface for generating backend code.
It coordinates all the individual file generators to produce a complete
ACT backend implementation.
"""

import os
from pathlib import Path
import shutil
from typing import List
import subprocess
import time
from dataclasses import dataclass

from .taidl import Accelerator

from .ir_buffer_rs_generator import generate_buffer_rs_file
from .ir_egraph_rs_generator import generate_egraph_rs_file
from .malloc_globals_cc_generator import generate_globals_file
from .malloc_instructions_h_generator import generate_instructions_file
from .malloc_parser_cc_generator import generate_parser_file
from .isel_applier_rs_generator import generate_applier_file
from .malloc_act_malloc_cc_generator import generate_act_malloc_file
from .isel_ir2isa_rewrites_txt_generator import generate_ir2isa_rewrites_txt_file
from .isel_ir2isa_rewrites_rs_generator import generate_ir2isa_rewrites_rs_file


@dataclass
class InstructionMetadata:
    name: str
    semantics_ast: object
    has_comp_attrs: bool
    comp_attrs: List[str]
    rhs_size: int


def _fmt_elapsed(seconds: float) -> str:
    """Stage-elapsed style: Xs, Xm YYs, Xh YYm."""
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


def _get_instruction_metadata(accelerator: Accelerator) -> List[InstructionMetadata]:
    """Extract instruction metadata needed for rewrite rule generation"""
    metadata_list = []
    for instruction in accelerator.instructions:
        if instruction.instr_semantics_ast:
            metadata = InstructionMetadata(
                name=instruction.instruction,
                semantics_ast=instruction.instr_semantics_ast,
                has_comp_attrs=len(instruction.comp_attr) > 0,
                comp_attrs=list(instruction.comp_attr),
                rhs_size=len(instruction.instr_inputs) + 1
            )
            metadata_list.append(metadata)
    return metadata_list


def generate_backend(accelerator: Accelerator, base_dir: str = None) -> None:
    """
    Generate complete ACT backend code for an accelerator.

    Args:
        accelerator: TAIDL Accelerator object
        base_dir: Base directory of the project. Defaults to accelerator.base_dir.
    """
    if base_dir is None:
        base_dir = accelerator.base_dir

    # Setup directories
    target_dir = os.path.join(base_dir, 'targets', accelerator.name)
    Path(target_dir).mkdir(parents=True, exist_ok=True)

    generic_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'generic')
    backend_gen_dir = os.path.join(target_dir, 'backend')

    start = time.perf_counter()

    # Copy generic backend structure
    if os.path.exists(backend_gen_dir):
        shutil.rmtree(backend_gen_dir)
    shutil.copytree(generic_dir, backend_gen_dir)

    instruction_metadata = _get_instruction_metadata(accelerator)

    # Generate rewrite rules
    generate_ir2isa_rewrites_txt_file(backend_gen_dir, instruction_metadata)

    # Generate Rust files
    generate_ir2isa_rewrites_rs_file(backend_gen_dir, instruction_metadata)

    generate_buffer_rs_file(backend_gen_dir, accelerator.instructions, accelerator.data_model)

    generate_egraph_rs_file(backend_gen_dir, accelerator.instructions)

    generate_applier_file(backend_gen_dir, accelerator.instructions)

    # Generate C++ malloc files
    generate_globals_file(backend_gen_dir, accelerator.data_model)

    generate_instructions_file(backend_gen_dir, accelerator.instructions, accelerator.data_model)

    generate_parser_file(backend_gen_dir, accelerator.instructions)

    generate_act_malloc_file(backend_gen_dir, accelerator.data_model)

    # Build the backend
    cargo_build_dir = os.path.join(backend_gen_dir, 'target')
    if os.path.exists(cargo_build_dir):
        shutil.rmtree(cargo_build_dir)
    subprocess.run(["cargo", "build", "--release"], cwd=backend_gen_dir,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    # Copy built backend to final destination
    build_backend_path = os.path.join(cargo_build_dir, 'release', 'backend')
    final_dest_path = os.path.join(base_dir, 'backends', accelerator.name)
    if os.path.exists(build_backend_path):
        Path(final_dest_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(build_backend_path, final_dest_path)
        elapsed = _fmt_elapsed(time.perf_counter() - start)
        print(f"      ACT-{accelerator.name} built | {elapsed}")
    else:
        raise RuntimeError("Backend build failed. Please check the build logs.")
