import { readFile, rename, writeFile } from "node:fs/promises";
import {
  Column,
  createChunkDataPool,
  DataTable,
  readFile as decode,
  getInputFormat,
  MemoryFileSystem,
  MemoryReadFileSystem,
  materializeToDataTable,
  writeCompressedPly,
  writePly,
  writeSpz,
} from "@playcanvas/splat-transform";

const SPZ_FARTHEST = 2047;

export async function openSplats(path) {
  const files = new MemoryReadFileSystem();
  files.set(path, new Uint8Array(await readFile(path)));
  const [source] = await decode({
    filename: path,
    inputFormat: getInputFormat(path),
    fileSystem: files,
  });
  return source;
}

export async function readSplats(path) {
  const source = await openSplats(path);
  const table = await materializeToDataTable(source, createChunkDataPool());
  await source.close();
  return table;
}

export async function saveSplats(table, path) {
  const files = new MemoryFileSystem();
  await writePly(
    {
      filename: "splats.ply",
      plyData: {
        comments: [],
        elements: [{ name: "vertex", dataTable: table }],
      },
    },
    files,
  );
  await writeFile(path, files.results.get("splats.ply"));
}

export async function saveViewerCopy(table, path) {
  const files = new MemoryFileSystem();
  const drawable = withExtraOpacityAsSize(table);
  const isFar = ["x", "y", "z"].some((axis) =>
    table.getColumnByName(axis).data.some((at) => Math.abs(at) > SPZ_FARTHEST),
  );
  const write = isFar ? writeCompressedPly : writeSpz;
  await write({ filename: "view", dataTable: drawable }, files);
  await writeFile(`${path}.part`, files.results.get("view"));
  await rename(`${path}.part`, path);
  return isFar ? ".ply" : ".spz";
}

function withExtraOpacityAsSize(table) {
  const opacity = table.getColumnByName("opacity_linear")?.data;
  if (!opacity) return table;
  const growth = opacity.map((value) => 0.5 * Math.log(Math.max(value, 1)));
  const columns = table.columns
    .filter(({ name }) => name !== "opacity_linear")
    .map(({ name, data }) =>
      name.startsWith("scale_")
        ? new Column(
            name,
            data.map((size, row) => size + growth[row]),
          )
        : new Column(name, data),
    );
  return new DataTable(columns, table.transform);
}
