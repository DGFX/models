import { Column, DataTable, Transform } from "@playcanvas/splat-transform";
import { saveSplats } from "../table.mjs";

const SH_C0 = 0.28209479177387814;
const SH_C1 = 0.4886025119029199;
const SUN = unit([-0.55, 0.75, -0.45]);
const SKY = [0.8, 0.9, 1.08];
const LAMP = [1.12, 1.02, 0.86];
const ISLAND = 3;
const LIGHTHOUSE = [-1.35, 0.75];
const HOUSE = [1.25, 0.55];
const WATER_LEVEL = -0.42;

const GLYPHS = {
  D: ["1110", "1001", "1001", "1001", "1110"],
  G: ["0111", "1000", "1011", "1001", "0111"],
  F: ["1111", "1000", "1110", "1000", "1000"],
  X: ["1001", "1001", "0110", "1001", "1001"],
};

let state = 7;
const splats = [];

addGround();
addCliff();
addWater();
addLighthouse();
addHouse();
addTree(2.25, -0.75, 1.15, [0.2, 0.42, 0.16]);
addTree(2.05, 1.75, 1.5, [0.16, 0.36, 0.17]);
addTree(-0.35, 2.15, 1.3, [0.23, 0.45, 0.14]);
addTree(-2.35, -0.55, 0.8, [0.62, 0.38, 0.1]);
addWord("DGFX");
addJetty();
addBoat();
addFlowers();
addFloaters();
await saveSplats(asTable(), process.argv[2]);

function random() {
  state = (state + 0x6d2b79f5) >>> 0;
  let mixed = Math.imul(state ^ (state >>> 15), 1 | state);
  mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
  return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
}

function normal() {
  return (
    Math.sqrt(-2 * Math.log(random() + 1e-12)) *
    Math.cos(2 * Math.PI * random())
  );
}

function between(low, high) {
  return low + (high - low) * random();
}

function unit(vector) {
  const length = Math.hypot(...vector) || 1;
  return vector.map((value) => value / length);
}

function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function mix(a, b, share) {
  return a.map((value, at) => value + (b[at] - value) * share);
}

function smooth(low, high, value) {
  const share = Math.min(Math.max((value - low) / (high - low), 0), 1);
  return share * share * (3 - 2 * share);
}

function lattice(x, y, z) {
  const seed = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453;
  return seed - Math.floor(seed);
}

function noise(x, y, z = 0) {
  const cell = [x, y, z].map(Math.floor);
  const [u, v, w] = [x, y, z].map((value, at) =>
    smooth(0, 1, value - cell[at]),
  );
  let sum = 0;
  for (let corner = 0; corner < 8; corner++) {
    const step = [corner & 1, (corner >> 1) & 1, corner >> 2];
    const share =
      (step[0] ? u : 1 - u) * (step[1] ? v : 1 - v) * (step[2] ? w : 1 - w);
    sum += share * lattice(...cell.map((value, at) => value + step[at]));
  }
  return sum;
}

function shadeAt([x, , z]) {
  let light = 1;
  for (const [cx, cz, radius] of [
    [...LIGHTHOUSE, 0.5],
    [...HOUSE, 0.8],
    [2.25, -0.75, 0.55],
    [2.05, 1.75, 0.6],
    [-0.35, 2.15, 0.6],
  ]) {
    const along = (x - cx) * 0.77 + (z - cz) * 0.63;
    const aside = Math.abs((x - cx) * 0.63 - (z - cz) * 0.77);
    const reach = radius * 2.6;
    if (along > -radius && along < reach) {
      light -=
        0.45 *
        (1 - smooth(radius * 0.6, radius, aside)) *
        (1 - smooth(reach * 0.6, reach, along));
    }
  }
  return Math.max(light, 0.5);
}

function add({
  at,
  facing,
  size,
  colour,
  opacity = 0.97,
  shade = 1,
  gloss = 0,
}) {
  const sunlight = Math.max(dot(facing, SUN), 0) * shade;
  const sky = 0.45 + 0.2 * facing[1];
  const lit = colour.map(
    (value, channel) =>
      value *
      (sky * SKY[channel] + 0.75 * sunlight * LAMP[channel]) *
      between(0.93, 1.07),
  );
  const mirrored = facing.map(
    (value, axis) => SUN[axis] - 2 * dot(SUN, facing) * value,
  );
  splats.push({
    at,
    facing,
    size: [size * between(0.8, 1.25), size * between(0.8, 1.25), size * 0.18],
    lit,
    opacity: Math.min(opacity * between(0.94, 1.02), 0.995),
    glint: mirrored.map((value) => value * gloss),
  });
}

function groundHeight(x, z) {
  const far = Math.hypot(x, z) / ISLAND;
  return (
    0.22 * (1 - far * far) +
    0.1 * (noise(x * 1.1 + 5, z * 1.1 + 9) - 0.5) -
    0.25 * smooth(0.86, 1, far)
  );
}

function pathShare(x, z) {
  const middle = 0.35 * Math.sin(z * 1.4) + 0.1;
  const toHouse = Math.abs(z - 0.1 - 0.12 * Math.sin(x * 3));
  const main = 1 - smooth(0.17, 0.23, Math.abs(x - middle));
  const side = x > middle && x < 1.25 ? 1 - smooth(0.11, 0.16, toHouse) : 0;
  return z < 1.1 ? Math.max(main, side) : 0;
}

function addGround() {
  for (let count = 0; count < 88000; count++) {
    const far = ISLAND * Math.sqrt(random());
    const angle = 2 * Math.PI * random();
    const x = far * Math.cos(angle);
    const z = far * Math.sin(angle);
    const y = groundHeight(x, z);
    const slope = 0.02;
    const facing = unit([
      groundHeight(x - slope, z) - groundHeight(x + slope, z),
      2 * slope,
      groundHeight(x, z - slope) - groundHeight(x, z + slope),
    ]);
    const patch = noise(x * 2.3, z * 2.3);
    const fine = noise(x * 22, z * 22);
    const grass = mix(
      [0.25, 0.46, 0.13],
      [0.5, 0.62, 0.2],
      patch * 0.7 + fine * 0.3,
    );
    const stone = mix([0.62, 0.56, 0.47], [0.84, 0.78, 0.67], fine);
    const sand = mix([0.8, 0.7, 0.48], [0.93, 0.84, 0.62], fine);
    const colour = mix(
      mix(grass, stone, pathShare(x, z)),
      sand,
      smooth(0.85, 0.93, far / ISLAND + 0.06 * (patch - 0.5)),
    );
    const isBlade = random() < 0.35 && pathShare(x, z) < 0.2 && far < 2.55;
    const lean = isBlade
      ? unit([facing[0] + normal() * 0.7, 0.6, facing[2] + normal() * 0.7])
      : facing;
    add({
      at: [x, y + (isBlade ? 0.03 * random() : 0), z],
      facing: lean,
      size: isBlade ? 0.012 : 0.014,
      colour,
      shade: shadeAt([x, y, z]),
    });
  }
}

function addCliff() {
  for (let count = 0; count < 42000; count++) {
    const angle = 2 * Math.PI * random();
    const down = random() ** 0.8;
    const rough =
      noise(Math.cos(angle) * 4 + 9, down * 5, Math.sin(angle) * 4 + 9) - 0.5;
    const radius =
      ISLAND *
      (1.01 - 0.72 * down ** 1.7) *
      (1 + 0.16 * rough * smooth(0, 0.15, down));
    const x = radius * Math.cos(angle);
    const z = radius * Math.sin(angle);
    const y = -0.27 - 1.6 * down + 0.05 * rough;
    const layer = noise(1, (y + 0.06 * rough) * 9, 3);
    const colour = mix(
      mix([0.4, 0.31, 0.24], [0.72, 0.6, 0.47], layer),
      [0.78, 0.68, 0.48],
      0.8 * (1 - smooth(0, 0.1, down)),
    );
    add({
      at: [x, y, z],
      facing: unit([
        Math.cos(angle) + normal() * 0.25,
        -0.35 + 1.2 * rough,
        Math.sin(angle) + normal() * 0.25,
      ]),
      size: 0.021,
      colour,
      shade: 0.75 + 0.5 * rough,
    });
  }
}

function addWater() {
  for (let count = 0; count < 52000; count++) {
    const far = Math.sqrt(between(2.35 ** 2, 4.6 ** 2));
    const angle = 2 * Math.PI * random();
    const x = far * Math.cos(angle);
    const z = far * Math.sin(angle);
    const wave = Math.sin(x * 5 + z * 3) * 0.5 + noise(x * 3, z * 3) - 0.5;
    const foam =
      (1 - smooth(2.95, 3.25, far + 0.25 * (noise(x * 4, z * 4) - 0.5))) *
      smooth(0.35, 0.65, noise(x * 14, z * 14));
    add({
      at: [x, WATER_LEVEL + 0.02 * wave, z],
      facing: unit([0.12 * Math.cos(x * 5 + z * 3), 1, 0.08 * wave]),
      size: 0.024,
      colour: mix(
        mix([0.12, 0.52, 0.6], [0.05, 0.27, 0.46], smooth(2.9, 4.4, far)),
        [0.95, 0.98, 1],
        foam * 0.85 + 0.08 * Math.max(wave, 0),
      ),
      opacity: far > 4.2 ? 0.97 * (1 - smooth(4.2, 4.65, far)) + 0.12 : 0.97,
      gloss: 0.12,
    });
  }
}

function addTube({ centre, from, to, radiusAt, count, colourAt, size }) {
  for (let made = 0; made < count; made++) {
    const share = random();
    const angle = 2 * Math.PI * random();
    const radius = radiusAt(share);
    const slope = (radiusAt(share + 0.01) - radius) / (0.01 * (to - from));
    add({
      at: [
        centre[0] + radius * Math.cos(angle),
        from + share * (to - from),
        centre[1] + radius * Math.sin(angle),
      ],
      facing: unit([Math.cos(angle), -slope, Math.sin(angle)]),
      size,
      colour: colourAt(share, angle),
    });
  }
}

function addDisc({ centre, height, radius, count, colour, size, facing = 1 }) {
  for (let made = 0; made < count; made++) {
    const far = radius * Math.sqrt(random());
    const angle = 2 * Math.PI * random();
    add({
      at: [
        centre[0] + far * Math.cos(angle),
        height,
        centre[1] + far * Math.sin(angle),
      ],
      facing: [0, facing, 0],
      size,
      colour,
    });
  }
}

function addLighthouse() {
  const centre = LIGHTHOUSE;
  const foot = groundHeight(...centre) - 0.05;
  const white = [0.95, 0.93, 0.88];
  const red = [0.78, 0.13, 0.1];
  addTube({
    centre,
    from: foot,
    to: foot + 0.22,
    radiusAt: () => 0.47,
    count: 4500,
    size: 0.013,
    colourAt: (share, angle) =>
      mix([0.5, 0.49, 0.47], [0.68, 0.66, 0.62], noise(angle * 9, share * 3)),
  });
  addDisc({
    centre,
    height: foot + 0.22,
    radius: 0.47,
    count: 2500,
    colour: [0.68, 0.66, 0.62],
    size: 0.013,
  });
  addTube({
    centre,
    from: foot + 0.22,
    to: foot + 2.35,
    radiusAt: (share) => 0.37 - 0.14 * share,
    count: 26000,
    size: 0.013,
    colourAt: (share, angle) => {
      const isDoor = share < 0.17 && Math.abs(angle - 4.9) < 0.28;
      const isWindow =
        Math.abs(angle - 4.9) < 0.17 &&
        [0.36, 0.72].some((height) => Math.abs(share - height) < 0.035);
      if (isDoor) return [0.2, 0.3, 0.42];
      if (isWindow) return [0.12, 0.16, 0.22];
      return Math.floor(share * 5) % 2 === 0 ? white : red;
    },
  });
  const deck = foot + 2.35;
  addDisc({
    centre,
    height: deck,
    radius: 0.36,
    count: 2000,
    colour: [0.25, 0.26, 0.29],
    size: 0.012,
  });
  addDisc({
    centre,
    height: deck - 0.03,
    radius: 0.36,
    count: 1500,
    colour: [0.25, 0.26, 0.29],
    size: 0.012,
    facing: -1,
  });
  for (const height of [0.09, 0.17]) {
    addTube({
      centre,
      from: deck + height,
      to: deck + height + 0.012,
      radiusAt: () => 0.35,
      count: 1100,
      size: 0.007,
      colourAt: () => [0.2, 0.2, 0.23],
    });
  }
  for (let post = 0; post < 14; post++) {
    const angle = (post / 14) * 2 * Math.PI;
    addTube({
      centre: [
        centre[0] + 0.35 * Math.cos(angle),
        centre[1] + 0.35 * Math.sin(angle),
      ],
      from: deck,
      to: deck + 0.18,
      radiusAt: () => 0.006,
      count: 60,
      size: 0.006,
      colourAt: () => [0.2, 0.2, 0.23],
    });
  }
  addTube({
    centre,
    from: deck,
    to: deck + 0.32,
    radiusAt: () => 0.18,
    count: 3500,
    size: 0.011,
    colourAt: (_, angle) =>
      ((angle * 8) / (2 * Math.PI)) % 1 < 0.13
        ? [0.22, 0.22, 0.25]
        : [1.5, 1.28, 0.62],
  });
  addTube({
    centre,
    from: deck + 0.32,
    to: deck + 0.6,
    radiusAt: (share) => Math.max(0.24 * (1 - share), 0.004),
    count: 3500,
    size: 0.011,
    colourAt: () => red,
  });
}

function addPanel({
  corner,
  right,
  up,
  count,
  size,
  colourAt,
  isInside = () => true,
}) {
  const facing = unit(cross(right, up));
  for (let made = 0; made < count; made++) {
    const u = random();
    const v = random();
    if (!isInside(u, v)) continue;
    add({
      at: corner.map((value, axis) => value + u * right[axis] + v * up[axis]),
      facing,
      size,
      colour: colourAt(u, v),
    });
  }
}

function addHouse() {
  const [x, z] = HOUSE;
  const floor = groundHeight(x, z) - 0.12;
  const wide = 1.25;
  const deep = 0.85;
  const tall = 0.72;
  const ridge = 0.5;
  const left = x - wide / 2;
  const front = z - deep / 2;
  const plaster = (u, v) =>
    mix([0.9, 0.84, 0.72], [0.98, 0.94, 0.84], noise(u * 14, v * 9));
  const isWindow = (u, v, middle) =>
    Math.abs(u - middle) < 0.09 && Math.abs(v - 0.58) < 0.17;
  const glass = (u, v, middle) =>
    Math.abs(u - middle) < 0.012 || Math.abs(v - 0.58) < 0.022
      ? [0.95, 0.94, 0.9]
      : [0.18, 0.3, 0.4];

  addPanel({
    corner: [left + wide, floor, front],
    right: [-wide, 0, 0],
    up: [0, tall, 0],
    count: 11000,
    size: 0.011,
    colourAt: (u, v) => {
      if (Math.abs(u - 0.5) < 0.09 && v < 0.62) return [0.12, 0.38, 0.4];
      for (const middle of [0.2, 0.8]) {
        if (isWindow(u, v, middle)) return glass(u, v, middle);
      }
      return plaster(u, v);
    },
  });
  addPanel({
    corner: [left, floor, front + deep],
    right: [wide, 0, 0],
    up: [0, tall, 0],
    count: 10000,
    size: 0.011,
    colourAt: (u, v) =>
      isWindow(u, v, 0.35) ? glass(u, v, 0.35) : plaster(u, v),
  });
  for (const side of [0, 1]) {
    addPanel({
      corner: [left + side * wide, floor, front + (1 - side) * deep].map(
        (value, axis) => (axis === 2 ? front + side * deep : value),
      ),
      right: [0, 0, side ? -deep : deep],
      up: [0, tall + ridge, 0],
      count: 10000,
      size: 0.011,
      colourAt: (u, v) =>
        Math.hypot((u - 0.5) * deep, (v - 0.55) * (tall + ridge)) < 0.13
          ? [0.18, 0.3, 0.4]
          : plaster(u, v),
      isInside: (u, v) => {
        const above = (v * (tall + ridge) - tall) / ridge;
        return above < 1 - Math.abs(2 * u - 1);
      },
    });
  }

  const over = 0.1;
  const run = deep / 2 + over;
  const drop = (ridge * run) / (deep / 2);
  const tiles = (u, v) =>
    mix(
      [0.55, 0.2, 0.1],
      [0.86, 0.42, 0.22],
      0.55 * noise(u * 34, Math.floor(v * 11)) + 0.45 * ((v * 11) % 1),
    );
  for (const side of [-1, 1]) {
    addPanel({
      corner: [
        x - (side * (wide + 2 * over)) / 2,
        floor + tall + ridge - drop,
        z - side * -run,
      ],
      right: [side * (wide + 2 * over), 0, 0],
      up: [0, drop, -side * run],
      count: 14000,
      size: 0.013,
      colourAt: tiles,
    });
  }
  const brick = (share, angle) =>
    mix([0.5, 0.24, 0.18], [0.68, 0.36, 0.27], noise(share * 14, angle * 5));
  addTube({
    centre: [x + 0.36, z + 0.17],
    from: floor + tall + 0.1,
    to: floor + tall + 0.72,
    radiusAt: () => 0.075,
    count: 2600,
    size: 0.01,
    colourAt: brick,
  });
  addDisc({
    centre: [x + 0.36, z + 0.17],
    height: floor + tall + 0.71,
    radius: 0.075,
    count: 300,
    colour: [0.15, 0.13, 0.13],
    size: 0.01,
  });
}

function addTree(x, z, tall, leaf) {
  const foot = groundHeight(x, z) - 0.04;
  addTube({
    centre: [x, z],
    from: foot,
    to: foot + tall * 0.6,
    radiusAt: (share) => 0.065 * tall * (1.25 - 0.6 * share),
    count: 1500,
    size: 0.011,
    colourAt: (share, angle) =>
      mix([0.28, 0.19, 0.12], [0.45, 0.32, 0.21], noise(angle * 6, share * 4)),
  });
  const crowns = Array.from({ length: 9 }, () => ({
    at: [
      x + normal() * 0.13 * tall,
      foot + tall * between(0.6, 1.05),
      z + normal() * 0.13 * tall,
    ],
    radius: tall * between(0.17, 0.27),
  }));
  for (let count = 0; count < 9500 * tall; count++) {
    const crown = crowns[Math.floor(random() * crowns.length)];
    const facing = unit([normal(), normal(), normal()]);
    const bumpy = crown.radius * between(0.82, 1.08);
    const at = crown.at.map((value, axis) => value + facing[axis] * bumpy);
    const depth = crowns.some(
      (other) =>
        Math.hypot(...at.map((value, axis) => value - other.at[axis])) <
        other.radius * 0.8,
    );
    if (depth) continue;
    add({
      at,
      facing: unit(facing.map((value) => value + normal() * 0.45)),
      size: 0.017,
      colour: mix(
        leaf,
        leaf.map((value) => value * 1.7),
        random() * 0.6,
      ),
      shade: 0.55 + 0.45 * smooth(-0.6, 0.5, facing[1]),
    });
  }
}

function addBox({ low, high, count, colourAt, size }) {
  const span = high.map((value, axis) => value - low[axis]);
  const areas = [span[1] * span[2], span[0] * span[2], span[0] * span[1]];
  const total = areas[0] + areas[1] + areas[2];
  for (let made = 0; made < count; made++) {
    let pick = random() * total;
    const axis = areas.findIndex((area) => {
      pick -= area;
      return pick < 0;
    });
    const side = random() < 0.5 ? 0 : 1;
    const at = low.map((value, along) => value + random() * span[along]);
    at[axis] = side ? high[axis] : low[axis];
    const facing = [0, 0, 0];
    facing[axis] = side ? 1 : -1;
    add({ at, facing, size, colour: colourAt(at) });
  }
}

function addWord(word) {
  const cell = 0.095;
  const step = 5 * cell;
  const start = -2.02;
  [...word].forEach((letter, place) => {
    GLYPHS[letter].forEach((row, line) => {
      [...row].forEach((dot_, column) => {
        if (dot_ === "0") return;
        const x = start + place * step + column * cell;
        const y = groundHeight(-1.1, -1.95) - 0.02 + (4 - line) * cell;
        addBox({
          low: [x, y, -2.02],
          high: [x + cell, y + cell, -1.86],
          count: 380,
          size: 0.0075,
          colourAt: (at) =>
            at[2] === -2.02 ? [1.15, 0.86, 0.2] : [0.62, 0.27, 0.06],
        });
      });
    });
  });
}

function addJetty() {
  const wood = ([x, y, z]) =>
    mix([0.42, 0.3, 0.2], [0.68, 0.52, 0.36], noise(x * 5, y * 20, z * 34));
  for (let plank = 0; plank < 19; plank++) {
    const z = -2.55 - plank * 0.078;
    addBox({
      low: [0.68, WATER_LEVEL + 0.2, z - 0.066],
      high: [1.12, WATER_LEVEL + 0.225, z],
      count: 420,
      size: 0.0095,
      colourAt: wood,
    });
  }
  for (const [x, z] of [
    [0.7, -2.9],
    [1.1, -2.9],
    [0.7, -3.5],
    [1.1, -3.5],
    [0.7, -4],
    [1.1, -4],
  ]) {
    addTube({
      centre: [x, z],
      from: WATER_LEVEL - 0.1,
      to: WATER_LEVEL + 0.36,
      radiusAt: () => 0.03,
      count: 480,
      size: 0.009,
      colourAt: (share, angle) => wood([angle, share, 0]),
    });
  }
}

function addBoat() {
  const [cx, cz] = [1.62, -3.45];
  for (let count = 0; count < 9000; count++) {
    const along = between(-1, 1);
    const isInner = random() < 0.4;
    const width =
      0.17 * Math.sqrt(1 - Math.abs(along) ** 2.6) * (isInner ? 0.86 : 1);
    const turn = Math.PI * random();
    const side = Math.cos(turn);
    const deep = Math.sin(turn);
    const rise = 0.06 * along * along;
    const isTrim = deep < 0.22;
    add({
      at: [
        cx + side * width,
        WATER_LEVEL + 0.13 + rise - deep * (isInner ? 0.12 : 0.15),
        cz + along * 0.48,
      ],
      facing: unit([
        side * (isInner ? -1 : 1),
        isInner ? deep : -deep * 0.6,
        0.6 * along,
      ]),
      size: 0.0105,
      colour: isInner
        ? [0.7, 0.52, 0.34]
        : isTrim
          ? [0.95, 0.93, 0.88]
          : [0.1, 0.35, 0.62],
    });
  }
  for (const seat of [-0.16, 0.18]) {
    addBox({
      low: [cx - 0.15, WATER_LEVEL + 0.08, cz + seat],
      high: [cx + 0.15, WATER_LEVEL + 0.095, cz + seat + 0.08],
      count: 500,
      size: 0.009,
      colourAt: () => [0.76, 0.58, 0.38],
    });
  }
}

function addFlowers() {
  const colours = [
    [0.95, 0.3, 0.4],
    [0.98, 0.85, 0.3],
    [0.92, 0.9, 0.98],
    [0.62, 0.38, 0.85],
  ];
  for (let count = 0; count < 5200; count++) {
    const far = 2.6 * Math.sqrt(random());
    const angle = 2 * Math.PI * random();
    const x = far * Math.cos(angle);
    const z = far * Math.sin(angle);
    if (noise(x * 2.6 + 3, z * 2.6) < 0.62 || pathShare(x, z) > 0.1) continue;
    const kind = Math.floor(noise(x * 1.7 + 20, z * 1.7) * 3.99);
    add({
      at: [x, groundHeight(x, z) + between(0.03, 0.06), z],
      facing: unit([normal() * 0.4, 1, normal() * 0.4]),
      size: 0.013,
      colour: colours[kind],
      shade: shadeAt([x, 0, z]),
    });
  }
}

function addFloaters() {
  for (let count = 0; count < 9000; count++) {
    const angle = 2 * Math.PI * random();
    const far = between(0.4, 5.6);
    const at = [
      far * Math.cos(angle),
      far < 3.3 ? between(3.6, 5) : between(0.7, 4.4),
      far * Math.sin(angle),
    ];
    const grey = between(0.45, 0.85);
    const size = 0.03 + 0.24 * random() ** 2;
    const isThick = random() < 0.012;
    splats.push({
      at,
      facing: unit([normal(), normal(), normal()]),
      size: [size, size * between(0.25, 1), size * between(0.1, 0.6)],
      lit: [grey * 1.02, grey, grey * between(0.85, 1.05)],
      opacity: isThick ? between(0.2, 0.7) : between(0.02, 0.095),
      glint: [0, 0, 0],
    });
  }
}

function turnTowards(facing) {
  const [x, y, z] = facing;
  const turn = z > -0.9999 ? unit([1 + z, -y, x, 0]) : [0, 1, 0, 0];
  const spin = Math.PI * random();
  const [c, s] = [Math.cos(spin), Math.sin(spin)];
  const [w, i, j] = turn;
  return [w * c, i * c + j * s, j * c - i * s, w * s];
}

function asTable() {
  const names = [
    ...["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"],
    ...Array.from({ length: 9 }, (_, at) => `f_rest_${at}`),
    ...["opacity", "scale_0", "scale_1", "scale_2"],
    ...["rot_0", "rot_1", "rot_2", "rot_3"],
  ];
  const data = Object.fromEntries(
    names.map((name) => [name, new Float32Array(splats.length)]),
  );
  splats.forEach(({ at, facing, size, lit, opacity, glint }, row) => {
    const flipped = [at[0], -at[1], at[2]];
    const shine = [glint[0], -glint[1], glint[2]];
    const turn = turnTowards([facing[0], -facing[1], facing[2]]);
    ["x", "y", "z"].forEach((name, axis) => {
      data[name][row] = flipped[axis] + normal() * 0.0015;
    });
    for (let part = 0; part < 4; part++) data[`rot_${part}`][row] = turn[part];
    for (let axis = 0; axis < 3; axis++) {
      data[`scale_${axis}`][row] = Math.log(size[axis]);
      data[`f_dc_${axis}`][row] = (Math.min(lit[axis], 1.05) - 0.5) / SH_C0;
      data[`f_rest_${axis * 3}`][row] = -shine[1] / SH_C1;
      data[`f_rest_${axis * 3 + 1}`][row] = shine[2] / SH_C1;
      data[`f_rest_${axis * 3 + 2}`][row] = -shine[0] / SH_C1;
    }
    data.opacity[row] = Math.log(opacity / (1 - opacity));
  });
  return new DataTable(
    names.map((name) => new Column(name, data[name])),
    Transform.PLY.clone(),
  );
}
