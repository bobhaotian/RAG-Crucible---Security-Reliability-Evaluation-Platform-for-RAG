// The components test/render.test.mjs renders on the server, bundled by
// `vite build --ssr` into .test-build/ssr (npm test does this): the panels
// themselves, not a copy, so a rule a component breaks fails a test. Also the
// evidence drawer's record loader, which test/funnel.test.mjs pages.
export { SingleRun } from "../src/App";
export { getEvidence } from "../src/api";
export { DiffTable } from "../src/DiffView";
export { EvidenceView, RecordCard } from "../src/Evidence";
export { Funnel } from "../src/Funnel";
export { TraceView } from "../src/Trace";
