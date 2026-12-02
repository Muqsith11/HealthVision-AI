import { useEffect, useState } from "react";
import { getModules, predict } from "./api";

const SERVER_DOWN =
  "Cannot reach the server. Is the Flask backend running on port 5001?";

const pretty = (label) =>
  label === "notumor"
    ? "No tumor"
    : label.charAt(0).toUpperCase() + label.slice(1).toLowerCase();

export default function Analyze() {
  const [modules, setModules] = useState([]);
  const [module, setModule] = useState("");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [explain, setExplain] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    getModules()
      .then((list) => {
        setModules(list);
        if (list.length) setModule(list[0].id);
      })
      .catch(() => setError(SERVER_DOWN));
  }, []);

  useEffect(() => {
    if (!file) {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const current = modules.find((m) => m.id === module);

  function onFileChange(event) {
    setFile(event.target.files[0] || null);
    setResult(null);
    setError("");
  }

  async function onSubmit(event) {
    event.preventDefault();
    if (!file || !module) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      setResult(await predict(module, file, explain));
    } catch (err) {
      setError(err instanceof TypeError ? SERVER_DOWN : err.message);
    } finally {
      setLoading(false);
    }
  }

  const bars = result
    ? Object.entries(result.probabilities).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <div className="layout">
      <section className="card">
        <h2>1. Choose an image</h2>
        <form onSubmit={onSubmit}>
          <label htmlFor="module">Analysis type</label>
          <select
            id="module"
            value={module}
            onChange={(e) => {
              setModule(e.target.value);
              setResult(null);
            }}
          >
            {modules.map((m) => (
              <option key={m.id} value={m.id}>
                {m.title}
              </option>
            ))}
          </select>
          {current && <p className="hint">Expected image: {current.image_type}</p>}

          <label htmlFor="image">Image file</label>
          <input id="image" type="file" accept="image/*" onChange={onFileChange} />

          {preview && <img className="preview" src={preview} alt="Selected upload" />}

          <label className="check">
            <input
              type="checkbox"
              checked={explain}
              onChange={(e) => setExplain(e.target.checked)}
            />
            Show heatmap (takes a little longer)
          </label>

          <button type="submit" disabled={!file || !module || loading}>
            {loading ? "Analyzing..." : "Analyze"}
          </button>
        </form>
        {error && <div className="error">{error}</div>}
      </section>

      <section className="card">
        <h2>2. Result</h2>
        {!result && !loading && <p className="hint">Results will appear here.</p>}
        {loading && <p className="hint">Running the model...</p>}
        {result && (
          <div>
            <p className="label-small">Model prediction</p>
            <p className="prediction">{pretty(result.prediction)}</p>
            <p className="hint">
              Model score: {(result.confidence * 100).toFixed(1)}%. This is the
              model's own score, not the chance that the result is correct.
            </p>

            <div className="bars">
              {bars.map(([label, value]) => (
                <div className="bar-row" key={label}>
                  <span>{pretty(label)}</span>
                  <div className="bar-track">
                    <div className="bar-fill" style={{ width: `${value * 100}%` }} />
                  </div>
                  <span className="bar-value">{(value * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>

            {result.heatmap_png_base64 && (
              <div className="heatmap">
                <p className="label-small">Where the model looked</p>
                <img
                  src={`data:image/png;base64,${result.heatmap_png_base64}`}
                  alt="Heatmap overlay on the analyzed image"
                />
                <p className="hint">{result.heatmap_note}</p>
              </div>
            )}

            {result.saved_to_history === false && (
              <p className="hint">This analysis could not be saved to the history.</p>
            )}
            <p className="disclaimer">{result.disclaimer}</p>
          </div>
        )}
      </section>
    </div>
  );
}