import { sortMortonColumns } from "@playcanvas/splat-transform";

const VOXEL = 0.05;
const BLOCK = 4 * VOXEL;
const SOLID_DENSITY = -Math.log(1 - 0.1);
const LEAST_CONTRIBUTION = 1 / 255;
const SIGMAS = 3;
const FANOUT = 8;

export function rowsWithoutFloaters(table) {
  const splats = worldSplats(table);
  const tree = boxTree(splats);
  const grid = gridOrigin(splats);
  const rows = new Uint32Array(splats.count);
  let kept = 0;
  for (let row = 0; row < splats.count; row++) {
    if (
      splats.opacity[row] >= SOLID_DENSITY ||
      isCentreSolid(row, splats, tree, grid) ||
      reachesSolidVoxel(row, splats, tree, grid)
    ) {
      rows[kept++] = row;
    }
  }
  return rows.subarray(0, kept);
}

function worldSplats(table) {
  const column = (name) => table.getColumnByName(name).data;
  const count = table.numRows;
  const centre = new Float64Array(count * 3);
  const extent = new Float64Array(count * 3);
  const turn = new Float64Array(count * 4);
  const sharpness = new Float64Array(count * 3);
  const opacity = new Float64Array(count);
  const positions = ["x", "y", "z"].map(column);
  const turns = ["rot_0", "rot_1", "rot_2", "rot_3"].map(column);
  const scales = ["scale_0", "scale_1", "scale_2"].map(column);
  const logits = column("opacity");
  const linear = table.getColumnByName("opacity_linear")?.data;
  const frame = new Float64Array(9);

  for (let row = 0; row < count; row++) {
    turnHalfwayAroundZ(centre, turn, row, positions, turns);
    opacity[row] = linear?.[row] ?? 1 / (1 + Math.exp(-logits[row]));
    loadFrame(frame, turn, row);
    for (let axis = 0; axis < 3; axis++) {
      sharpness[row * 3 + axis] = Math.exp(-scales[axis][row]);
    }
    for (let axis = 0; axis < 3; axis++) {
      let half = 0;
      for (let local = 0; local < 3; local++) {
        half +=
          Math.abs(frame[local * 3 + axis]) *
          Math.exp(scales[local][row]) *
          SIGMAS;
      }
      extent[row * 3 + axis] = Number.isFinite(half) ? half : 0;
    }
  }
  return { count, centre, extent, turn, sharpness, opacity };
}

function turnHalfwayAroundZ(centre, turn, row, positions, turns) {
  centre[row * 3] = -positions[0][row];
  centre[row * 3 + 1] = -positions[1][row];
  centre[row * 3 + 2] = positions[2][row];
  const [w, x, y, z] = turns.map((data) => data[row]);
  const length = Math.hypot(w, x, y, z);
  turn[row * 4] = -z / length;
  turn[row * 4 + 1] = -y / length;
  turn[row * 4 + 2] = x / length;
  turn[row * 4 + 3] = w / length;
}

function loadFrame(frame, turn, row) {
  const w = turn[row * 4];
  const x = turn[row * 4 + 1];
  const y = turn[row * 4 + 2];
  const z = turn[row * 4 + 3];
  frame[0] = 1 - 2 * (y * y + z * z);
  frame[1] = 2 * (x * y + w * z);
  frame[2] = 2 * (x * z - w * y);
  frame[3] = 2 * (x * y - w * z);
  frame[4] = 1 - 2 * (x * x + z * z);
  frame[5] = 2 * (y * z + w * x);
  frame[6] = 2 * (x * z + w * y);
  frame[7] = 2 * (y * z - w * x);
  frame[8] = 1 - 2 * (x * x + y * y);
}

function gridOrigin({ count, centre, extent }) {
  const least = [Infinity, Infinity, Infinity];
  for (let at = 0; at < count * 3; at++) {
    least[at % 3] = Math.min(least[at % 3], centre[at] - extent[at]);
  }
  return least.map((value) => Math.floor(value / BLOCK) * BLOCK);
}

function boxTree({ count, centre, extent }) {
  const order = new Uint32Array(count).map((_, row) => row);
  const axis = (offset) =>
    Float32Array.from({ length: count }, (_, row) => centre[row * 3 + offset]);
  sortMortonColumns(axis(0), axis(1), axis(2), order);

  const levels = [];
  let size = count;
  do {
    const below = levels.at(-1);
    const childCount = size;
    size = Math.ceil(size / FANOUT);
    const boxes = new Float64Array(size * 6);
    for (let node = 0; node < size; node++) {
      const box = node * 6;
      boxes.fill(Infinity, box, box + 3);
      boxes.fill(-Infinity, box + 3, box + 6);
      const end = Math.min((node + 1) * FANOUT, childCount);
      for (let child = node * FANOUT; child < end; child++) {
        for (let side = 0; side < 3; side++) {
          const at = below ? child * 6 + side : order[child] * 3 + side;
          const low = below ? below[at] : centre[at] - extent[at];
          const high = below ? below[at + 3] : centre[at] + extent[at];
          boxes[box + side] = Math.min(boxes[box + side], low);
          boxes[box + 3 + side] = Math.max(boxes[box + 3 + side], high);
        }
      }
    }
    levels.push(boxes);
  } while (size > 1);
  return { order, levels };
}

const stack = [];

function visitOverlapping(low, high, { count, centre, extent }, tree, visit) {
  const { order, levels } = tree;
  stack.length = 0;
  stack.push(levels.length - 1, 0);
  while (stack.length > 0) {
    const node = stack.pop();
    const level = stack.pop();
    const boxes = levels[level];
    const box = node * 6;
    if (
      boxes[box] > high[0] ||
      boxes[box + 1] > high[1] ||
      boxes[box + 2] > high[2] ||
      boxes[box + 3] < low[0] ||
      boxes[box + 4] < low[1] ||
      boxes[box + 5] < low[2]
    ) {
      continue;
    }
    const childCount = level > 0 ? levels[level - 1].length / 6 : count;
    const end = Math.min((node + 1) * FANOUT, childCount);
    for (let child = node * FANOUT; child < end; child++) {
      if (level > 0) {
        stack.push(level - 1, child);
        continue;
      }
      const row = order[child];
      const at = row * 3;
      const isApart =
        centre[at] - extent[at] > high[0] ||
        centre[at + 1] - extent[at + 1] > high[1] ||
        centre[at + 2] - extent[at + 2] > high[2] ||
        centre[at] + extent[at] < low[0] ||
        centre[at + 1] + extent[at + 1] < low[1] ||
        centre[at + 2] + extent[at + 2] < low[2];
      if (!isApart && visit(row)) return true;
    }
  }
  return false;
}

const scratchFrame = new Float64Array(9);

function upperBoundOfOpacityIn(row, middle, half, splats) {
  const { centre, turn, sharpness, opacity } = splats;
  loadFrame(scratchFrame, turn, row);
  const x = middle[0] - centre[row * 3];
  const y = middle[1] - centre[row * 3 + 1];
  const z = middle[2] - centre[row * 3 + 2];
  let squared = 0;
  for (let local = 0; local < 3; local++) {
    const a = scratchFrame[local * 3];
    const b = scratchFrame[local * 3 + 1];
    const c = scratchFrame[local * 3 + 2];
    const spread =
      Math.abs(a) * half[0] + Math.abs(b) * half[1] + Math.abs(c) * half[2];
    const away = Math.abs(a * x + b * y + c * z) - spread;
    if (away > 0) squared += (away * sharpness[row * 3 + local]) ** 2;
  }
  return opacity[row] * Math.exp(-0.5 * squared);
}

const nearest = [0, 0, 0];
const NO_SIZE = [0, 0, 0];

function opacityInVoxel(row, middle, splats) {
  for (let axis = 0; axis < 3; axis++) {
    nearest[axis] = Math.min(
      Math.max(splats.centre[row * 3 + axis], middle[axis] - VOXEL / 2),
      middle[axis] + VOXEL / 2,
    );
  }
  return upperBoundOfOpacityIn(row, nearest, NO_SIZE, splats);
}

function isCentreSolid(row, splats, tree, grid) {
  const middle = grid.map((origin, axis) => {
    const along = splats.centre[row * 3 + axis] - origin;
    const block = Math.floor(along / BLOCK);
    const voxel = Math.floor((along - block * BLOCK) / VOXEL) & 3;
    return origin + (block * 4 + voxel + 0.5) * VOXEL;
  });
  let density = 0;
  return visitOverlapping(
    middle.map((value) => value - VOXEL / 2),
    middle.map((value) => value + VOXEL / 2),
    splats,
    tree,
    (other) => {
      density += opacityInVoxel(other, middle, splats);
      return density >= SOLID_DENSITY;
    },
  );
}

function reachesSolidVoxel(row, splats, tree, grid) {
  const { centre, turn, sharpness, opacity } = splats;
  const squaredReach = 2 * Math.log(opacity[row] / LEAST_CONTRIBUTION);
  if (!(squaredReach >= 0)) return false;
  loadFrame(scratchFrame, turn, row);
  const first = [0, 0, 0];
  const last = [0, 0, 0];
  for (let axis = 0; axis < 3; axis++) {
    let variance = 0;
    for (let local = 0; local < 3; local++) {
      variance +=
        (scratchFrame[local * 3 + axis] / sharpness[row * 3 + local]) ** 2;
    }
    const reach = Math.sqrt(squaredReach * variance) * (1 + 1e-9);
    const along = centre[row * 3 + axis] - grid[axis];
    first[axis] = Math.ceil((along - reach) / VOXEL - 0.5);
    last[axis] = Math.floor((along + reach) / VOXEL - 0.5);
    if (first[axis] > last[axis]) return false;
  }

  const contributes = (voxels, half) =>
    upperBoundOfOpacityIn(row, voxels, half, splats) >= LEAST_CONTRIBUTION;
  const neighbours = [];
  const isNextToOpaque = visitOverlapping(
    first.map((voxel, axis) => grid[axis] + voxel * VOXEL),
    last.map((voxel, axis) => grid[axis] + (voxel + 1) * VOXEL),
    splats,
    tree,
    (other) => {
      neighbours.push(other);
      if (opacity[other] < SOLID_DENSITY) return false;
      const middle = grid.map(
        (origin, axis) =>
          origin +
          (Math.floor((centre[other * 3 + axis] - origin) / VOXEL) + 0.5) *
            VOXEL,
      );
      return contributes(middle, NO_SIZE);
    },
  );
  if (isNextToOpaque) return true;

  const searches = [{ first, last, neighbours }];
  while (searches.length > 0) {
    const search = searches.pop();
    const middle = [0, 0, 0];
    const halfOfCentres = [0, 0, 0];
    const halfOfVoxels = [0, 0, 0];
    let longest = 0;
    for (let axis = 0; axis < 3; axis++) {
      const from = search.first[axis];
      const to = search.last[axis];
      middle[axis] = grid[axis] + ((from + to + 1) / 2) * VOXEL;
      halfOfCentres[axis] = ((to - from) / 2) * VOXEL;
      halfOfVoxels[axis] = halfOfCentres[axis] + VOXEL / 2;
      if (to - from > search.last[longest] - search.first[longest]) {
        longest = axis;
      }
    }
    if (!contributes(middle, halfOfCentres)) continue;

    const isVoxel = search.first[longest] === search.last[longest];
    let density = 0;
    const near = search.neighbours.filter((other) => {
      for (let axis = 0; axis < 3; axis++) {
        const at = other * 3 + axis;
        const apart = Math.abs(centre[at] - middle[axis]);
        if (apart > splats.extent[at] + halfOfVoxels[axis]) return false;
      }
      density += isVoxel
        ? opacityInVoxel(other, middle, splats)
        : upperBoundOfOpacityIn(other, middle, halfOfVoxels, splats);
      return true;
    });
    if (density < SOLID_DENSITY) continue;
    if (isVoxel) return true;

    const split = Math.floor(
      (search.first[longest] + search.last[longest]) / 2,
    );
    searches.push(
      {
        first: search.first.with(longest, split + 1),
        last: search.last,
        neighbours: near,
      },
      {
        first: search.first,
        last: search.last.with(longest, split),
        neighbours: near,
      },
    );
  }
  return false;
}
