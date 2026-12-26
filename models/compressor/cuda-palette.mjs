import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

const run = promisify(execFile);

const read = async (path) => {
  const { buffer, byteOffset, byteLength } = await readFile(path);
  return buffer.slice(byteOffset, byteOffset + byteLength);
};

export const searchPalette = async ({ points, weights, ...search }) => {
  const folder = await mkdtemp(join(tmpdir(), "palette-"));
  try {
    await writeFile(join(folder, "points"), points);
    await writeFile(join(folder, "weights"), weights);
    const { stdout } = await run(
      "python",
      ["-m", "models.compressor.tool_palette", folder, JSON.stringify(search)],
      { cwd: "/root" },
    );
    process.stdout.write(stdout);
    return {
      centroids: new Float32Array(await read(join(folder, "entries"))),
      labels: new Uint32Array(await read(join(folder, "labels"))),
    };
  } finally {
    await rm(folder, { recursive: true });
  }
};
