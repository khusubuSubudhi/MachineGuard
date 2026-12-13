import { useLocation } from "react-router-dom";

const pageTitles: Record<string, string> = {
  "/": "Machine health",
  "/upload": "Upload signal",
  "/analysis": "Analysis results",
  "/history": "Analysis history",
  "/recommendations": "Maintenance recommendations",
};

export default function Navbar() {
  const { pathname } = useLocation();
  const title = pageTitles[pathname] ?? "Machine health";

  return (
    <header className="topbar">
      <div>
        <p className="eyebrow">MACHINAGUARD WORKSPACE</p>
        <h1>{title}</h1>
      </div>

      <span className="connection-label">
        Signal analysis workspace
      </span>
    </header>
  );
}