import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { LogOut, Plus, ShieldCheck } from "lucide-react";
import { api } from "../api/client";
import { useAuth } from "../context/AuthContext";

export default function Navbar() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [aiOnline, setAiOnline] = useState(null);

  useEffect(() => {
    let active = true;
    const ping = async () => {
      try {
        const res = await api.getAiHealth();
        if (active) setAiOnline(Boolean(res.online));
      } catch {
        if (active) setAiOnline(false);
      }
    };
    ping();
    const timer = setInterval(ping, 30000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  const handleLogout = () => {
    logout();
    navigate("/login");
  };

  return (
    <header className="navbar">
      <div className="navbar-inner">
        <Link to="/" className="brand">
          <span className="brand-icon">
            <ShieldCheck size={20} />
          </span>
          <span>ClaimGuard</span>
        </Link>

        <div className="nav-actions">
          <span
            className="ai-pill"
            title="Live status of Python FastAPI AI service (port 8000)"
          >
            <span className={`dot ${aiOnline === true ? "online" : aiOnline === false ? "offline" : ""}`} />
            {aiOnline === true ? "AI Service Online" : aiOnline === false ? "AI Service Offline" : "Checking AI..."}
          </span>

          {user ? (
            <>
              <Link to="/claims/new" className="btn btn-primary btn-sm">
                <Plus size={15} />
                New Claim
              </Link>
              <span className="user-chip">{user.name}</span>
              <button type="button" onClick={handleLogout} className="btn btn-secondary btn-sm">
                <LogOut size={15} />
                Logout
              </button>
            </>
          ) : (
            <>
              <Link to="/login" className="btn btn-secondary btn-sm">
                Sign In
              </Link>
              <Link to="/register" className="btn btn-primary btn-sm">
                Register
              </Link>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
