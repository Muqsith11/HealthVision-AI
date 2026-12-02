import { useCallback, useEffect, useState } from "react";
import { getHistory, getModules } from "./api";

const SERVER_DOWN =
  "Cannot reach the server. Is the Flask backend running on port 5001?";

const pretty = (label) =>
  label === "notumor"
    ? "No tumor"
    : label.charAt(0).toUpperCase() + label.slice(1).toLowerCase();

export default function History() {
  const [rows, setRows] = useState(null);
  const [titles, setTitles] = useState({});
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [history, modules] = await Promise.all([getHistory(50), getModules()]);
      setRows(history);
      setTitles(Object.fromEntries(modules.map((m) => [m.id, m.title])));
    } catch (err) {
      setRows(null);
      setError(err instanceof TypeError ? SERVER_DOWN : err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  return (
    <section className="card">
      <div className="history-head">
        <h2>Recent analyses</h2>
        <button className="secondary" onClick={load} disabled={loading}>
          {loading ? "Loading..." : "Refresh"}
        </button>
      </div>
      <p className="hint">
        Only the result is stored (type, prediction and score). Uploaded images
        and file names are never saved.
      </p>

      {error && <div className="error">{error}</div>}
      {rows && rows.length === 0 && (
        <p className="hint">No analyses yet. Run one from the Analyze tab.</p>
      )}

      {rows && rows.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Analysis</th>
                <th>Prediction</th>
                <th>Model score</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.id}>
                  <td>{new Date(row.created_at).toLocaleString()}</td>
                  <td>{titles[row.module] || row.module}</td>
                  <td>{pretty(row.prediction)}</td>
                  <td>{(row.confidence * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}