import { chmodSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [tool, search] = process.argv.slice(2);

const CHANGES = [
  [
    "const sizedByError = options.paletteSize === undefined && !!createDevice;",
    "const sizedByError = options.paletteSize === undefined;",
  ],
  [
    "const gpuDevice = createDevice ? await createDevice() : undefined;",
    `const { searchPalette } = await import('${search}');
            return searchPalette({
                points: layers.shRest,
                weights: shPaletteWeights(layers.geometric[7], layers.geometric[4], layers.geometric[5], layers.geometric[6]),
                columns: restCount,
                count: paletteSize,
                iterations,
                target: colorError,
                most: version === 3 ? MAX_SH_PALETTE : 65536
            });
            const gpuDevice = undefined;`,
  ],
];

let code = readFileSync(join(tool, "dist/cli-one-block.mjs"), "utf8");
for (const [before, after] of CHANGES) {
  const parts = code.split(before);
  if (parts.length !== 2) {
    throw new Error(
      `Found ${parts.length - 1} times, expected once: ${before}`,
    );
  }
  code = parts.join(after);
}
writeFileSync(join(tool, "dist/cli-cuda.mjs"), code);

const program = readFileSync(join(tool, "bin/cli-one-block.mjs"), "utf8");
writeFileSync(
  join(tool, "bin/cli-cuda.mjs"),
  program.replace("cli-one-block.mjs", "cli-cuda.mjs"),
);
chmodSync(join(tool, "bin/cli-cuda.mjs"), 0o755);
