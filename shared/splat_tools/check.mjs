import { open } from "node:fs/promises";
import { extname } from "node:path";
import { openSplats, readSplats } from "./table.mjs";

const PLAUSIBLE_SHARE = 0.9;
const FARTHEST = 1e6;
const LARGEST_LOG_SIZE = 12;
const BROKEN = "This file is broken or not a splat file.";
const COLUMNS = [
  ...["x", "y", "z", "opacity"],
  ...["scale_0", "scale_1", "scale_2"],
  ...["rot_0", "rot_1", "rot_2", "rot_3"],
];

const FIRST_BYTES = {
  ".ply": [[0x70, 0x6c, 0x79]],
  ".sog": [[0x50, 0x4b, 0x03, 0x04]],
  ".spz": [
    [0x1f, 0x8b],
    [0x4e, 0x47, 0x53, 0x50],
  ],
};

const [path, mostSplats] = process.argv.slice(2);
console.log(JSON.stringify(await check()));

async function check() {
  if (!(await startsLikeItsType())) {
    return { error: "This file is not what its name says." };
  }
  try {
    const source = await openSplats(path);
    const announced = source.meta.numGaussians;
    await source.close();
    if (announced > Number(mostSplats)) return tooMany(announced);

    const table = await readSplats(path);
    const splats = table.numRows;
    if (splats > Number(mostSplats)) return tooMany(splats);
    if (splats === 0) return { error: "This file holds no splats." };
    if (COLUMNS.some((name) => !table.getColumnByName(name))) {
      return { error: "This file holds points or a mesh, not splats." };
    }
    return isPlausible(table) ? { splats } : { error: BROKEN };
  } catch (error) {
    console.error(error);
    return { error: BROKEN };
  }
}

function tooMany(splats) {
  const million = (count) => Number((count / 1e6).toFixed(2));
  return {
    error: `This file has ${million(splats)} million splats. The limit is ${million(mostSplats)} million.`,
  };
}

async function startsLikeItsType() {
  const file = await open(path);
  const { buffer } = await file.read(Buffer.alloc(4), 0, 4, 0);
  await file.close();
  const isLike = (bytes) => bytes.every((byte, at) => buffer[at] === byte);
  const expected = FIRST_BYTES[extname(path)];
  return expected
    ? expected.some(isLike)
    : !Object.values(FIRST_BYTES).flat().some(isLike);
}

function isPlausible(table) {
  const within = (name, limit) => {
    const { data } = table.getColumnByName(name);
    return (row) => Math.abs(data[row]) <= limit;
  };
  const checks = [
    ...["x", "y", "z"].map((name) => within(name, FARTHEST)),
    ...["scale_0", "scale_1", "scale_2"].map((name) =>
      within(name, LARGEST_LOG_SIZE),
    ),
  ];
  let plausible = 0;
  for (let row = 0; row < table.numRows; row++) {
    if (checks.every((isFine) => isFine(row))) plausible++;
  }
  return plausible >= PLAUSIBLE_SHARE * table.numRows;
}
