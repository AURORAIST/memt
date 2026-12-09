"""Two-dimensional coordinates, fixed layouts and edge tiles; no tensor imports."""

from dataclasses import dataclass, replace


@dataclass(frozen=True, order=True)
class TileKey:
    matrix_id: str
    layout_epoch: int
    row: int
    column: int


@dataclass(frozen=True)
class Region:
    matrix_id: str
    row_start: int
    row_stop: int
    column_start: int
    column_stop: int

    def __post_init__(self):
        if not isinstance(self.matrix_id, str) or not self.matrix_id:
            raise ValueError("Expected a nonempty rectangular matrix region")
        row_start, row_stop = self.row_start, self.row_stop
        column_start, column_stop = self.column_start, self.column_stop
        if (
            type(row_start) is not int
            or type(row_stop) is not int
            or type(column_start) is not int
            or type(column_stop) is not int
            or row_start < 0
            or column_start < 0
            or row_start >= row_stop
            or column_start >= column_stop
        ):
            raise ValueError("Expected a nonempty rectangular matrix region")

    @property
    def shape(self):
        return self.row_stop - self.row_start, self.column_stop - self.column_start

    def contains(self, other):
        return self.matrix_id == other.matrix_id and (
            self.row_start <= other.row_start <= other.row_stop <= self.row_stop
            and self.column_start
            <= other.column_start
            <= other.column_stop
            <= self.column_stop
        )

    def intersection(self, other):
        if self.matrix_id != other.matrix_id:
            return None
        bounds = (
            max(self.row_start, other.row_start),
            min(self.row_stop, other.row_stop),
            max(self.column_start, other.column_start),
            min(self.column_stop, other.column_stop),
        )
        if bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
            return None
        return Region(self.matrix_id, *bounds)


@dataclass(frozen=True)
class MatrixDescriptor:
    matrix_id: str
    shape: tuple[int, int]
    tile_shape: tuple[int, int]
    dtype: str = "float32"
    layout_epoch: int = 0
    layout: str = "row_major"

    def __post_init__(self):
        if (
            not isinstance(self.matrix_id, str)
            or not 1 <= len(self.matrix_id.encode()) <= 128
        ):
            raise ValueError("Matrix ID must be a nonempty string of at most 128 bytes")
        for name in ("shape", "tile_shape"):
            value = getattr(self, name)
            if len(value) != 2 or any(
                type(n) is not int or not (0 if name == "shape" else 1) <= n < 2**63
                for n in value
            ):
                raise ValueError(
                    "Matrix dimensions must be nonnegative and tile dimensions positive"
                )
            object.__setattr__(self, name, tuple(value))
        if self.dtype != "float32" or self.layout != "row_major":
            raise ValueError("This backend supports FP32 row-major matrices")
        if type(self.layout_epoch) is not int or not 0 <= self.layout_epoch < 2**63:
            raise ValueError("Invalid layout epoch")
        # Descriptors are immutable, so the full region is built once instead of
        # on every plan, tile or coverage query.
        object.__setattr__(
            self,
            "_region",
            Region(self.matrix_id, 0, self.shape[0], 0, self.shape[1])
            if all(self.shape)
            else None,
        )
        # Matrices covered by a single tile reuse one prepared coordinate pair.
        object.__setattr__(
            self,
            "_single_tile",
            (TileKey(self.matrix_id, self.layout_epoch, 0, 0), self._region)
            if self._region is not None and tuple(self.tile_shape) == self.shape
            else None,
        )

    @property
    def region(self):
        return self._region

    @property
    def nbytes(self):
        return self.shape[0] * self.shape[1] * 4

    def resized(self, shape):
        return replace(self, shape=tuple(shape))

    def tiles(self, region=None):
        single = self._single_tile
        if single is not None and (
            region is None or region is self._region or region == self._region
        ):
            return (single,)
        return self._tiles(region)

    def _tiles(self, region):
        if not all(self.shape):
            if region is not None:
                raise ValueError("An empty matrix has no addressable regions")
            return
        if region is None:
            region = self._region
        elif not self._region.contains(region):
            raise ValueError("Region is outside matrix bounds")
        height, width = self.tile_shape
        rows, columns = self.shape
        for row in range(
            region.row_start // height, (region.row_stop - 1) // height + 1
        ):
            for column in range(
                region.column_start // width, (region.column_stop - 1) // width + 1
            ):
                tile = Region(
                    self.matrix_id,
                    row * height,
                    min((row + 1) * height, rows),
                    column * width,
                    min((column + 1) * width, columns),
                )
                yield TileKey(self.matrix_id, self.layout_epoch, row, column), tile
