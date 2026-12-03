"""Configuration types shared by DeepGEMM selection and JIT generation."""

from dataclasses import dataclass
from typing import Literal, Optional, Protocol


GEMM_TYPE_NORMAL = "mate::deep_gemm::GemmType::Normal"

GEMM_TYPE_BATCHED = "mate::deep_gemm::GemmType::Batched"

GEMM_TYPE_M_GROUPED_CONTIGUOUS = "mate::deep_gemm::GemmType::MGroupedContiguous"

GEMM_TYPE_M_GROUPED_CONTIGUOUS_PSUM = (
    "mate::deep_gemm::GemmType::MGroupedContiguousWithPsumLayout"
)

GEMM_TYPE_M_GROUPED_MASKED = "mate::deep_gemm::GemmType::MGroupedMasked"

FP8_SCALE_ACCUMULATION_MODE_AUTO = "auto"

FP8_SCALE_ACCUMULATION_MODE_ITERATIVE = "iterative"

FP8_SCALE_ACCUMULATION_MODE_DUAL_BUFFER = "dualbuffer"

DEEP_GEMM_EPILOGUE_GEMM = "gemm"

DEEP_GEMM_EPILOGUE_HEAD_SPLITS = "head_splits"

DEEP_GEMM_EPILOGUE_QUANTIZE = "quantize"


@dataclass(frozen=True)
class GemmDesc:
    """Logical problem used for configuration selection, not a JIT cache key.

    Dense BMM currently launches one normal GEMM per batch; m/n/k describe
    that individual GEMM. num_mps is the effective device budget (including
    runtime overrides), or None when unavailable during dry-run/AOT.
    physical_num_mps distinguishes full-device use from a reduced MP budget;
    Callers normalize operand dtypes and scale layout before building this
    descriptor; selection does not revalidate the original tensor/scale storage.
    """

    arch: str
    kind: str
    gemm_type: str
    m: int
    n: int
    k: int
    dtype_a: str
    dtype_b: str
    dtype_d: str
    major_a_mode: str
    major_b_mode: str
    num_mps: Optional[int] = None
    physical_num_mps: Optional[int] = None
    scale_recipe_a: tuple[int, int] = (1, 32)
    scale_recipe_b: tuple[int, int] = (1, 32)

    def get_mma_element_bits(self) -> int:
        """Compute operand width; mixed FP8/FP4 uses FP8 MMA after conversion."""
        if self.kind in ("fp8", "fp8_fp4"):
            return 8
        if self.kind in ("fp4", "mtfp4"):
            return 4
        if self.kind in ("bf16", "fp16"):
            return 16
        raise ValueError(f"Unsupported MMA kind: {self.kind}")


Mp32ScaleLoadMode = Literal["double_buffered", "preload_all"]


@dataclass(frozen=True)
class Mp32ScaleLoadConfig:
    """A uses policy. B shares it unless policy_b is set. Zero k_tiles uses runtime K."""

    policy: Mp32ScaleLoadMode = "double_buffered"
    k_tiles: int = 0
    policy_b: Mp32ScaleLoadMode | None = None

    def __post_init__(self) -> None:
        if type(self.k_tiles) is not int or self.k_tiles < 0:
            raise ValueError("k_tiles must be a nonnegative integer")
        for mode in (
            self.policy,
            self.policy if self.policy_b is None else self.policy_b,
        ):
            if mode not in ("double_buffered", "preload_all"):
                raise ValueError(f"Unknown MP32 scale load policy: {mode!r}")
            if mode == "preload_all" and self.k_tiles == 0:
                raise ValueError("preload_all requires a fixed positive K tile count")
        if self.policy_b == self.policy:
            object.__setattr__(self, "policy_b", None)


@dataclass(frozen=True)
class Mp32TmeLoadConfig:
    """A/B TME loads per unrolled group. Zero k_tiles uses the runtime loop."""

    k_tiles: int = 0
    tiles_per_group: int = 1

    def __post_init__(self) -> None:
        if type(self.k_tiles) is not int or self.k_tiles < 0:
            raise ValueError("TME k_tiles must be a nonnegative integer")
        if type(self.tiles_per_group) is not int or self.tiles_per_group <= 0:
            raise ValueError("TME tiles_per_group must be a positive integer")
        if self.k_tiles == 0 and self.tiles_per_group != 1:
            raise ValueError("Dynamic K requires one TME load tile per group")
        if self.k_tiles % self.tiles_per_group:
            raise ValueError("TME tiles_per_group must divide k_tiles")


@dataclass(frozen=True)
class Mp32TileKPartition:
    """MMA squads along K and the squads sharing the reduced output fragment."""

    slices: int = 1
    reducers: int = 1

    def __post_init__(self) -> None:
        if not (
            type(self.slices) is int
            and type(self.reducers) is int
            and 1 <= self.reducers <= self.slices <= 8
            and self.slices % self.reducers == 0
        ):
            raise ValueError(
                "MP32 tile K requires 1..8 slices and a positive reducer count dividing slices"
            )


@dataclass(frozen=True)
class GemmJitConfig:
    """JIT options; omitted instruction extents retain builder defaults."""

    tile_m: int
    tile_n: int
    stages: int
    num_mma_warp_squads: int
    scale_accumulation_mode: Optional[str] = None
    tile_k: Optional[int] = None
    schedule: str = "normal"
    use_tme_epilogue: bool = False
    grid_mode: str = "persistent"
    lsu_store_elements: int = 1
    num_ctas: int = 0  # Launch-only override on calibrated shapes.
    scale_load: Mp32ScaleLoadConfig = Mp32ScaleLoadConfig()
    tme_b_outer_cache_hint: str = "normal"
    tme_load: Mp32TmeLoadConfig = Mp32TmeLoadConfig()
    tile_k_partition: Mp32TileKPartition = Mp32TileKPartition()
    instruction_m: Optional[int] = None
    instruction_n: Optional[int] = None

    @classmethod
    def from_mp32_tiled_mma(
        cls,
        tile_shape: tuple[int, int, int],
        atom_layout_mnk: tuple[int, int, int],
        *,
        stages: int,
        reducers: int = 1,
        grid_mode: str = "persistent",
    ) -> "GemmJitConfig":
        """Build an MP32 configuration from a CTA tile and its spatial SQMMA layout."""
        if (
            len(tile_shape) != 3
            or len(atom_layout_mnk) != 3
            or any(
                type(extent) is not int or extent < 1
                for extent in (*tile_shape, *atom_layout_mnk)
            )
        ):
            raise ValueError(
                "TileShape and AtomLayoutMNK require three positive integer extents"
            )
        if any(
            tile_extent % squad_count
            for tile_extent, squad_count in zip(tile_shape, atom_layout_mnk)
        ):
            raise ValueError(
                "Each atom layout extent must divide the corresponding tile extent"
            )
        tile_m, tile_n, tile_k = tile_shape
        squads_m, squads_n, num_k_slices = atom_layout_mnk
        return cls(
            tile_m,
            tile_n,
            stages,
            squads_m * squads_n * num_k_slices,
            tile_k=tile_k // num_k_slices,
            instruction_m=tile_m // squads_m,
            instruction_n=tile_n // squads_n,
            tile_k_partition=Mp32TileKPartition(num_k_slices, reducers),
            grid_mode=grid_mode,
        )


@dataclass(frozen=True)
class Layout:
    """Compute tile, instruction shape and CTA schedule.

    None instruction extents request builder selection. Explicit extents can
    describe narrower instructions, but the backend must support them before
    the plan can be converted to a runnable JIT configuration.
    """

    tile_m: int
    tile_n: int
    tile_k: int
    schedule: Literal["normal", "pingpong"] = "normal"
    use_tme_epilogue: bool = False
    lsu_store_elements: int = 1
    tile_k_partition: Mp32TileKPartition = Mp32TileKPartition()
    instruction_m: Optional[int] = None
    instruction_n: Optional[int] = None

    def mp32_instruction_shape(self) -> tuple[int, int, int]:
        """Resolve M/N overrides and derive K from the one-K-slice mainloop."""
        extents = []
        for tile, requested, supported in (
            (self.tile_m, self.instruction_m, (128, 64, 32)),
            (self.tile_n, self.instruction_n, (128, 64, 32)),
        ):
            extent = (
                requested
                if requested is not None
                else next(
                    (value for value in supported if tile > 0 and tile % value == 0), 0
                )
            )
            extents.append(extent)
        return extents[0], extents[1], self.tile_k


@dataclass(frozen=True)
class StorageConfig:
    """Storage requirements, not a second implementation of SMEM swizzling.

    A/B storage scales with pipeline depth. Optional TME output contributes
    fixed per-consumer-group buffers and an alignment requirement.
    """

    load_block_m: int
    load_block_n: int
    smem_bytes_per_stage: int
    smem_fixed_bytes: int
    smem_alignment: int


@dataclass(frozen=True)
class PipelineConfig:
    num_stages: int
    smem_size: int


@dataclass(frozen=True)
class LaunchConfig:
    """Per-CTA thread roles and the mapping of CTAs to output tiles."""

    num_threads: int
    num_load_warp_squads: int
    num_mma_warp_squads: int  # Per consumer group.
    num_consumer_groups: int = 1
    grid_mode: str = "persistent"
    num_ctas: int = 0


@dataclass(frozen=True)
class GemmConfig:
    """Kernel configuration, including storage, pipeline and thread roles."""

    layout: Layout
    storage_config: StorageConfig
    pipeline_config: PipelineConfig
    launch_config: LaunchConfig
    scale_load: Mp32ScaleLoadConfig = Mp32ScaleLoadConfig()
    tme_b_outer_cache_hint: str = "normal"
    tme_load: Mp32TmeLoadConfig = Mp32TmeLoadConfig()

    def to_jit_config(self) -> GemmJitConfig:
        """Convert the selected layout and pipeline into compilation options."""
        layout = self.layout
        if layout.schedule not in ("normal", "pingpong"):
            raise ValueError("Unsupported MP32 schedule")
        instruction_m, instruction_n, _ = layout.mp32_instruction_shape()
        default_m, default_n, _ = Layout(
            layout.tile_m, layout.tile_n, layout.tile_k
        ).mp32_instruction_shape()
        return GemmJitConfig(
            tile_m=layout.tile_m,
            tile_n=layout.tile_n,
            tile_k=layout.tile_k,
            stages=self.pipeline_config.num_stages,
            num_mma_warp_squads=self.launch_config.num_mma_warp_squads,
            instruction_m=None if instruction_m == default_m else instruction_m,
            instruction_n=None if instruction_n == default_n else instruction_n,
            schedule=layout.schedule,
            use_tme_epilogue=layout.use_tme_epilogue,
            grid_mode=self.launch_config.grid_mode,
            num_ctas=self.launch_config.num_ctas,
            lsu_store_elements=layout.lsu_store_elements,
            scale_load=self.scale_load,
            tme_load=self.tme_load,
            tile_k_partition=layout.tile_k_partition,
            tme_b_outer_cache_hint=self.tme_b_outer_cache_hint,
        )


@dataclass(frozen=True)
class DeepGemmGemmKernelConfig:
    """Full compilation key; field order is part of frozen-config serialization."""

    kind: str
    gemm_type: str
    tile_m: int
    tile_n: int
    tile_k: int
    stages: int
    num_mma_warp_squads: int
    quant_tile: int = 0
    scale_accumulation_mode: str = FP8_SCALE_ACCUMULATION_MODE_ITERATIVE
    epilogue: str = DEEP_GEMM_EPILOGUE_GEMM
    head_splits: tuple[int, int, int] = (0, 0, 0)
    major_b_mode: str = "K"
    arch: str = "3.1"
    dtype_a: str = "e4m3"
    dtype_b: str = "e4m3"
    dtype_d: str = "bf16"
    major_a_mode: str = "K"
    schedule: str = "normal"
    use_tme_epilogue: bool = False
    output_scale_format: str = "ue8m0"
    scale_recipe_a: tuple[int, int] = (1, 32)
    scale_recipe_b: tuple[int, int] = (1, 32)
    grid_mode: str = "persistent"
    lsu_store_elements: int = 1
    static_problem_n: int = 0
    scale_load: Mp32ScaleLoadConfig = Mp32ScaleLoadConfig()
    tme_b_outer_cache_hint: str = "normal"
    static_problem_m: int = 0
    tme_load: Mp32TmeLoadConfig = Mp32TmeLoadConfig()
    tile_k_partition: Mp32TileKPartition = Mp32TileKPartition()
    fixed_problem_k: int = 0
    instruction_m: int = 0
    instruction_n: int = 0

    @property
    def static_problem_shape(self) -> tuple[int, int, int] | None:
        if self.fixed_problem_k:
            return self.static_problem_m, self.static_problem_n, self.fixed_problem_k
        return None


@dataclass(frozen=True)
class LayoutInfo:
    """Work-distribution metrics for geometric ranking."""

    layout: Layout
    num_waves: int
    last_wave_util: float  # Tail work divided by the effective MP budget.


class ArchSpec(Protocol):
    """Architecture-specific selection policy."""

    @staticmethod
    def supports(desc: GemmDesc) -> bool: ...

    @staticmethod
    def get_num_mps(desc: GemmDesc) -> int: ...

    @staticmethod
    def get_layout_candidates(desc: GemmDesc) -> tuple[Layout, ...]: ...

    @staticmethod
    def get_storage_config(desc: GemmDesc, layout: Layout) -> StorageConfig: ...

    @staticmethod
    def get_pipeline_config(
        desc: GemmDesc, layout: Layout, storage: StorageConfig
    ) -> Optional[PipelineConfig]: ...

    @staticmethod
    def get_launch_config(desc: GemmDesc, layout: Layout) -> LaunchConfig: ...

    @staticmethod
    def get_layout_info(desc: GemmDesc, config: GemmConfig) -> LayoutInfo: ...

    @staticmethod
    def compare(a: LayoutInfo, b: LayoutInfo) -> bool: ...
