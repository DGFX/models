import { createRoot } from "react-dom/client";

const root = document.getElementById("root");
if (!root) throw new Error("index.html has no #root element");

createRoot(root).render(
  <main>
    <h1>DGFX models</h1>
    <p>No model is trained yet, so there is nothing to test here.</p>
  </main>,
);
