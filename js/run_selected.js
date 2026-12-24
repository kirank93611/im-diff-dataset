// Adds a play button to the small toolbar above a selected shot box.
// One press runs only the selected boxes (and whatever they need), not the whole workflow.
import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "im-diff.run-selected",
  commands: [
    {
      id: "ImDiff.RunSelected",
      label: "Run only the selected boxes",
      icon: "pi pi-play",
      function: () => app.extensionManager.command.execute("Comfy.QueueSelectedOutputNodes"),
    },
  ],
  getSelectionToolboxCommands: (item) => (item?.isSubgraphNode?.() ? ["ImDiff.RunSelected"] : []),
});
