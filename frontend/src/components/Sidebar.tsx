import { Link, NavLink } from "react-router-dom";

const navigationItems = [
  { to: "/", label: "Dashboard", end: true },
  { to: "/upload", label: "Upload signal" },
  { to: "/analysis", label: "Analysis" },
  { to: "/history", label: "History" },
  { to: "/recommendations", label: "Recommendations" },
];

export default function Sidebar() {
  return (
    <aside className="sidebar">
      <Link to="/" className="brand">
        <span className="brand-mark">M</span>
        <span>MachinaGuard</span>
      </Link>

      <p className="sidebar-label">WORKSPACE</p>

      <nav className="navigation" aria-label="Main navigation">
        {navigationItems.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.end}
            className={({ isActive }) =>
              isActive ? "navigation-link active" : "navigation-link"
            }
          >
            {item.label}
          </NavLink>
        ))}
      </nav>

      <p className="sidebar-note">Predictive maintenance dashboard</p>
    </aside>
  );
}