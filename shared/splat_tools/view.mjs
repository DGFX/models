import { readSplats, saveViewerCopy } from "./table.mjs";

const [splatPath, viewPath] = process.argv.slice(2);
const splats = await readSplats(splatPath);
const type = await saveViewerCopy(splats, viewPath);
console.log(JSON.stringify({ splats: splats.numRows, type }));
