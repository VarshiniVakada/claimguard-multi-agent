export default function ScoreMeter({ label, value = 0, inverse = false }) {
  const pct = Math.max(0, Math.min(100, Math.round(Number(value) * 100)));

  let color = "#047857";
  if (inverse) {
    color = pct >= 55 ? "#be123c" : pct >= 25 ? "#b45309" : "#047857";
  } else {
    color = pct >= 60 ? "#047857" : pct >= 35 ? "#b45309" : "#64748b";
  }

  return (
    <div className="meter-item">
      <div className="meter-head">
        <span>{label}</span>
        <span>{pct}%</span>
      </div>
      <div className="meter-track">
        <div className="meter-fill" style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  );
}
