import Analyze from "./Analyze";
import "./App.css";

export default function App() {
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
      <main>
        <Analyze />
      </main>
    </div>
  );
}