import { readFile, writeFile } from "node:fs/promises";
import { rowsWithoutFloaters } from "./floaters.mjs";

const [columnsPath, rowsPath, ...names] = process.argv.slice(2);
const { buffer, byteOffset, byteLength } = await readFile(columnsPath);
const values = new Float32Array(buffer, byteOffset, byteLength / 4);
const numRows = values.length / names.length;
const columns = new Map(
  names.map((name, at) => [
    name,
    { data: values.subarray(at * numRows, (at + 1) * numRows) },
  ]),
);
if (!columns.has("opacity")) {
  columns.set("opacity", columns.get("opacity_linear"));
}
const table = { numRows, getColumnByName: (name) => columns.get(name) };
await writeFile(rowsPath, rowsWithoutFloaters(table));
