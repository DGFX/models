import { processDataTable } from "@playcanvas/splat-transform";
import {
  readSplats,
  saveSplats,
  saveViewerCopy,
} from "../../shared/splat_tools/table.mjs";
import { rowsWithoutFloaters } from "./floaters.mjs";

const [inputPath, viewPath, keptPath] = process.argv.slice(2);
const splats = await processDataTable(await readSplats(inputPath), [
  { kind: "filterNaN" },
]);
await saveViewerCopy(splats, viewPath);
const kept = splats.clone({ rows: rowsWithoutFloaters(splats) });
await saveSplats(kept, keptPath);
console.log(JSON.stringify({ splats: kept.numRows }));
