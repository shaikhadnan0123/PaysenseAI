import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

export default function PlotlyChart({ data, layout = {}, style = { width: "100%", height: 320 } }) {
  const containerRef = useRef(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: "#cbd5e1", family: "Inter, system-ui, sans-serif", size: 12 },
      margin: { t: 28, r: 16, b: 42, l: 56 },
      xaxis: { gridcolor: "rgba(148,163,184,0.12)", zeroline: false },
      yaxis: { gridcolor: "rgba(148,163,184,0.12)", zeroline: false },
      ...layout,
    };

    Plotly.react(el, data, mergedLayout, { responsive: true, displayModeBar: false });

    const observer = new ResizeObserver(() => {
      if (el) Plotly.Plots.resize(el);
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
    };
  }, [data, layout]);

  return <div ref={containerRef} style={style} />;
}
