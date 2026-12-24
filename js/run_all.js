// Adds a "Run all shots" button to the Dataset Shot box: one press queues every shot in the list.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const say = (severity, detail) =>
  app.extensionManager.toast.add({ severity, summary: "Dataset Shot", detail, life: 8000 });

async function runAll(node) {
  const get = (name) => node.widgets.find((w) => w.name === name);
  const reply = await api.fetchApi("/im-diff/count", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ shot_list: get("shot_list").value, my_shots: get("my_shots").value }),
  });
  const { count, error } = await reply.json();
  if (error) return say("error", error); // a mistake in the list shows now, not an hour later
  const number = get("shot_number");
  if (number.value > count) number.value = 1;
  const first = number.value;
  const left = count - first + 1;
  say("info", `Queued ${left} images: shots ${first} to ${count}.`);
  await app.queuePrompt(0, left);
}

app.registerExtension({
  name: "im-diff.run-all-shots",
  nodeCreated(node) {
    if (node.comfyClass !== "ImDiff_DatasetShot") return;
    const button = node.addWidget("button", "Run all shots", null, () => runAll(node), { serialize: false });
    button.serialize = false;
  },
});
