import { useState } from "react";
import Analyze from "./Analyze";
import History from "./History";
import "./App.css";

export default function App() {
  const [tab, setTab] = useState("analyze");

  return (
    <div className="app">
      <header className="header">
        <h1>HealthVision AI</h1>
        <p>Explainable medical image analysis</p>
      </header>
      <div className="banner">
        Research prototype for decision support only. It is not a medical
        diagnosis and must not replace review by a qualified clinician.
      </div>

      <nav className="tabs">
        <button
          className={tab === "analyze" ? "tab active" : "tab"}
          onClick={() => setTab("analyze")}
        >
          Analyze
        </button>
        <button
          className={tab === "history" ? "tab active" : "tab"}
          onClick={() => setTab("history")}
        >
          History
        </button>
      </nav>

      <main>
        <div hidden={tab !== "analyze"}>
          <Analyze />
        </div>
        {tab === "history" && <History />}
      </main>
    </div>
  );
}