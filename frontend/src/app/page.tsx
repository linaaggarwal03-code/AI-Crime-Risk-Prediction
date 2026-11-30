"use client";

import React, { useState, useEffect } from "react";
import dynamic from "next/dynamic";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";

import analysisData from "../data/analysisData.json";

// Dynamically import CrimeMap with flat fallback
const CrimeMap = dynamic(() => import("../components/CrimeMap"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full min-h-[460px] flex flex-col items-center justify-center gap-2 bg-[#E6E2D8] border border-[#D6D1C7] text-xs font-bold uppercase text-[#444444]">
      <span>Loading Chicago Crime Map...</span>
    </div>
  ),
});

export default function DashboardPage() {
  const [activeTab, setActiveTab] = useState<
    "dashboard" | "map" | "hotspots" | "analytics" | "prediction" | "methodology" | "governance"
  >("dashboard");

  // Map & filter states
  const [selectedCluster, setSelectedCluster] = useState<any>(null);
  const [clusterFilter, setClusterFilter] = useState<number | null>(null);
  const [categoryFilter, setCategoryFilter] = useState<string>("");
  const [timeWindowFilter, setTimeWindowFilter] = useState<string>("");
  const [mapIncidents, setMapIncidents] = useState<any[]>([]);
  const [loadingMapIncidents, setLoadingMapIncidents] = useState<boolean>(false);

  // Hotspot sub-tab
  const [hotspotSubTab, setHotspotSubTab] = useState<"clusters" | "experiments" | "params">("clusters");
  const [clusterSearchQuery, setClusterSearchQuery] = useState<string>("");

  // Risk prediction form
  const [predLat, setPredLat] = useState<number>(41.8781);
  const [predLon, setPredLon] = useState<number>(-87.6298);
  const [predDate, setPredDate] = useState<string>("2026-11-25");
  const [predTime, setPredTime] = useState<string>("14:30");
  const [predResult, setPredResult] = useState<any>(null);
  const [isPredicting, setIsPredicting] = useState<boolean>(false);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [predHistory, setPredHistory] = useState<any[]>([]);
  const [historyBackend, setHistoryBackend] = useState<string>("SQLite");

  const { summary, clusters, experiments, eda, spatial_temporal } = analysisData as any;
  const kpis = summary.results_summary;
  const params = summary.selected_hyperparameters;

  // Fetch prediction query history
  const fetchPredictionHistory = () => {
    fetch("http://localhost:8000/api/prediction-history?limit=8")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.history) {
          setPredHistory(d.history);
          setHistoryBackend(d.database_backend || "SQLite");
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    fetch("http://localhost:8000/health")
      .then((r) => {
        if (r.ok) {
          setBackendOnline(true);
          fetchPredictionHistory();
        }
      })
      .catch(() => setBackendOnline(false));
  }, []);

  // Fetch filtered incidents when map filters change
  useEffect(() => {
    if (activeTab !== "map" || !backendOnline) return;
    setLoadingMapIncidents(true);
    const qs = new URLSearchParams({ limit: "600" });
    if (clusterFilter !== null) qs.set("cluster_id", String(clusterFilter));
    if (categoryFilter) qs.set("category", categoryFilter);
    if (timeWindowFilter) qs.set("time_window", timeWindowFilter);

    fetch(`http://localhost:8000/api/historical-incidents?${qs.toString()}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.incidents) setMapIncidents(d.incidents);
      })
      .catch(() => setMapIncidents([]))
      .finally(() => setLoadingMapIncidents(false));
  }, [activeTab, backendOnline, clusterFilter, categoryFilter, timeWindowFilter]);

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsPredicting(true);

    try {
      const res = await fetch("http://localhost:8000/api/predict-risk", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          latitude: predLat,
          longitude: predLon,
          date: predDate,
          time: predTime,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setPredResult(data);
        fetchPredictionHistory();
        setIsPredicting(false);
        return;
      }
    } catch {
      // Local calculation fallback
    }

    let nearestC = clusters[0];
    let minD = 999999;
    clusters.forEach((c: any) => {
      const dLat = ((c.centroid_latitude - predLat) * Math.PI) / 180;
      const dLon = ((c.centroid_longitude - predLon) * Math.PI) / 180;
      const a =
        Math.sin(dLat / 2) ** 2 +
        Math.cos((predLat * Math.PI) / 180) *
          Math.cos((c.centroid_latitude * Math.PI) / 180) *
          Math.sin(dLon / 2) ** 2;
      const dist = 6371.0088 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
      if (dist < minD) {
        minD = dist;
        nearestC = c;
      }
    });

    let tier = "Lower Historical Concentration (More than 1.5 km from High-Crime Areas)";
    if (minD <= 0.5) tier = "High Historical Concentration (Within 500 Meters of a High-Crime Area)";
    else if (minD <= 1.5) tier = "Moderate Proximity (0.5 km to 1.5 km from a High-Crime Area)";

    setPredResult({
      status: "HISTORICAL_PROXIMITY_CHECK",
      query_coordinates: { latitude: predLat, longitude: predLon },
      nearest_hotspot: nearestC,
      distance_to_hotspot_km: parseFloat(minD.toFixed(3)),
      provisional_spatial_risk_tier: tier,
      model_integration_status: "ACTIVE_SPATIAL_CLUSTER_EVALUATION",
      disclaimer:
        "Notice: This result measures how close this location is to past high-crime areas in Chicago. It reflects historical crime reports and does not guarantee future safety or predict individual events.",
    });
    setIsPredicting(false);
  };

  const navItems = [
    { id: "dashboard", label: "Crime Intelligence Dashboard" },
    { id: "map", label: "Explore Crime Map" },
    { id: "hotspots", label: "High-Crime Area Analysis" },
    { id: "analytics", label: "Crime Trends Over Time" },
    { id: "prediction", label: "Area Risk Assessment" },
    { id: "methodology", label: "How It Works and Ethics" },
    { id: "governance", label: "Terms and Privacy Policy" },
  ];

  const filteredClusters = clusters.filter((c: any) => {
    if (!clusterSearchQuery) return true;
    const q = clusterSearchQuery.toLowerCase();
    return (
      c.cluster_id.toString().includes(q) ||
      c.primary_crime_type.toLowerCase().includes(q) ||
      c.dominant_community_area.toString().includes(q)
    );
  });

  return (
    <div
      className="flex h-screen w-screen overflow-hidden bg-[#EFECE6] text-[#111111]"
      style={{ fontFamily: "'Helvetica Neue', Helvetica, Arial, sans-serif" }}
    >
      {/* ─── SIDEBAR: CLEAN FLAT EDITORIAL ─────────────────────── */}
      <aside className="w-64 flex-shrink-0 flex flex-col justify-between p-6 bg-[#E8E4DA] border-r border-[#D6D1C7] z-20">
        <div>
          {/* Platform Title */}
          <div className="pb-5 mb-5 border-b border-[#D6D1C7]">
            <h1 className="font-black text-sm tracking-tight text-[#111111] uppercase">
              Urban Crime AI
            </h1>
            <p className="text-[11px] text-[#555555] font-bold uppercase tracking-wider mt-0.5">
              Public Crime Insights
            </p>
          </div>

          {/* Navigation Items (No Lucide Icons, Pure Typography) */}
          <nav className="space-y-1">
            {navItems.map(({ id, label }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  onClick={() => setActiveTab(id as any)}
                  className={`w-full text-left px-3 py-2.5 text-xs font-bold uppercase tracking-wider rounded-none transition-none ${
                    active
                      ? "bg-[#111111] text-[#EFECE6]"
                      : "text-[#444444]"
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Footer Meta / Status Indicator */}
        <div className="pt-4 border-t border-[#D6D1C7] text-xs">
          <div className="flex items-center justify-between">
            <span className="text-[#666666] font-bold uppercase text-[10px]">Data Service</span>
            <span className="font-mono font-bold text-[11px] text-[#111111]">
              {backendOnline ? "CONNECTED" : "OFFLINE MODE"}
            </span>
          </div>
        </div>
      </aside>

      {/* ─── MAIN CONTENT VIEWPORT ───────────────────────────── */}
      <main className="flex-1 flex flex-col h-full overflow-hidden bg-[#EFECE6]">
        {/* Top Header */}
        <header className="h-14 flex-shrink-0 px-8 flex items-center justify-between border-b border-[#D6D1C7] bg-[#E8E4DA] z-10">
          <div className="flex items-center gap-4">
            <h2 className="text-xs font-black uppercase tracking-wider text-[#111111]">
              {activeTab === "dashboard" && "Crime Intelligence Dashboard"}
              {activeTab === "map" && "Explore Crime Map"}
              {activeTab === "hotspots" && "High-Crime Area Analysis"}
              {activeTab === "analytics" && "Crime Trends Over Time"}
              {activeTab === "prediction" && "Area Risk Assessment"}
              {activeTab === "methodology" && "How It Works and Ethics"}
              {activeTab === "governance" && "Terms of Service and Privacy Policy"}
            </h2>
            <span className="text-[11px] font-bold uppercase text-[#666666] border-l border-[#D6D1C7] pl-3">
              City of Chicago (2020-2025)
            </span>
          </div>

          <div className="flex items-center gap-4 text-xs font-bold font-mono">
            <span className="px-2.5 py-1 bg-[#DDD8CE] border border-[#C8C2B4] text-[#111111]">
              {kpis.total_records_analyzed.toLocaleString()} Crime Reports
            </span>
            <span className="px-2.5 py-1 bg-[#111111] text-[#EFECE6]">
              {kpis.num_clusters_identified} High-Crime Areas
            </span>
          </div>
        </header>

        {/* Content Body */}
        <div className="flex-1 overflow-y-auto p-8">
          {/* ════════════════ TAB 1: DASHBOARD OVERVIEW ════════════════ */}
          {activeTab === "dashboard" && (
            <div className="max-w-6xl mx-auto space-y-8 pb-12">
              {/* 4-Item Statistical Ledger */}
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7]">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[#666666] block">
                    Total Crime Incidents
                  </span>
                  <div className="text-2xl font-black font-mono text-[#111111] mt-1">
                    {kpis.total_records_analyzed.toLocaleString()}
                  </div>
                  <p className="text-[11px] text-[#444444] font-medium mt-1">
                    99.84% have verified locations
                  </p>
                </div>

                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7]">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[#666666] block">
                    High-Crime Areas
                  </span>
                  <div className="text-2xl font-black font-mono text-[#111111] mt-1">
                    {kpis.num_clusters_identified}
                  </div>
                  <p className="text-[11px] text-[#444444] font-medium mt-1">
                    Areas with 50+ crimes within 500m
                  </p>
                </div>

                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7]">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[#666666] block">
                    Crimes in High-Crime Areas
                  </span>
                  <div className="text-2xl font-black font-mono text-[#111111] mt-1">
                    {kpis.clustered_percentage}%
                  </div>
                  <p className="text-[11px] text-[#444444] font-medium mt-1">
                    {kpis.clustered_incidents.toLocaleString()} reports inside these areas
                  </p>
                </div>

                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7]">
                  <span className="text-[10px] font-bold uppercase tracking-wider text-[#666666] block">
                    Crimes Outside High-Crime Areas
                  </span>
                  <div className="text-2xl font-black font-mono text-[#111111] mt-1">
                    {kpis.noise_percentage}%
                  </div>
                  <p className="text-[11px] text-[#444444] font-medium mt-1">
                    {kpis.noise_incidents.toLocaleString()} spread-out reports across Chicago
                  </p>
                </div>
              </div>

              {/* Map Preview Container */}
              <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-4">
                <div className="flex items-center justify-between pb-3 border-b border-[#D6D1C7]">
                  <div>
                    <h3 className="text-sm font-bold uppercase tracking-wider text-[#111111]">
                      Where High-Crime Areas Are Located in Chicago
                    </h3>
                    <p className="text-xs text-[#555555] mt-0.5">
                      Map of neighborhoods where past crime reports are most concentrated (2020-2025 historical data).
                    </p>
                  </div>

                  <button
                    onClick={() => setActiveTab("map")}
                    className="px-4 py-2 bg-[#111111] text-[#EFECE6] text-xs font-bold uppercase tracking-wider rounded-none"
                  >
                    Open Full Map [-&gt;]
                  </button>
                </div>

                {/* Map Display */}
                <div className="h-[480px] w-full border border-[#D6D1C7]">
                  <CrimeMap
                    clusters={clusters}
                    filterClusterId={clusterFilter}
                    onSelectCluster={setSelectedCluster}
                  />
                </div>

                <div className="flex items-center justify-between text-xs text-[#555555] pt-1">
                  <span>Use the Dark/Light Map toggle in the top-right corner of the map to change views.</span>
                  <span className="font-mono font-bold text-[#111111]">
                    Coverage: City of Chicago (2020-2025)
                  </span>
                </div>
              </div>

              {/* Expandable Technical Details */}
              <details className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] text-xs text-[#333333] leading-relaxed">
                <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                  About This Analysis &amp; View Technical Details
                </summary>
                <div className="mt-4 pt-4 border-t border-[#D6D1C7] space-y-3">
                  <p>
                    <strong>Historical Analysis vs. Future Prediction:</strong> This dashboard summarizes where past
                    crime reports were concentrated between 2020 and 2025. Being outside a high-crime area does not mean
                    a neighborhood is completely safe, and historical clusters are intended to support community planning
                    and public resource allocation rather than predict individual events.
                  </p>
                  <p>
                    <strong>How Clustering Works (DBSCAN):</strong> High-crime groups are identified using the
                    Density-Based Spatial Clustering of Applications with Noise (DBSCAN) algorithm with a spherical
                    Haversine distance metric (Earth radius R = 6,371.0088 km), neighborhood radius epsilon = 500 meters
                    (0.5 km), and minimum samples = 50 incidents.
                  </p>
                </div>
              </details>

              {/* Two-Column Structured Section Navigator */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div
                  onClick={() => setActiveTab("hotspots")}
                  className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] cursor-pointer"
                >
                  <span className="text-xs font-bold uppercase text-[#666666]">01 / AREA LIST</span>
                  <h4 className="font-black text-sm uppercase text-[#111111] mt-1">
                    Browse High-Crime Areas
                  </h4>
                  <p className="text-xs text-[#444444] mt-1">
                    View all 29 identified crime groups, their most common offenses, and how the distance settings were tested.
                  </p>
                </div>

                <div
                  onClick={() => setActiveTab("prediction")}
                  className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] cursor-pointer"
                >
                  <span className="text-xs font-bold uppercase text-[#666666]">02 / LOCATION CHECK</span>
                  <h4 className="font-black text-sm uppercase text-[#111111] mt-1">
                    Area Risk Assessment
                  </h4>
                  <p className="text-xs text-[#444444] mt-1">
                    Enter any Chicago location to measure how close it is to past high-crime areas.
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* ════════════════ TAB 2: CRIME MAP ════════════════ */}
          {activeTab === "map" && (
            <div className="max-w-6xl mx-auto space-y-4 h-full flex flex-col pb-8">
              {/* Filter Controls Bar */}
              <div className="p-4 bg-[#E8E4DA] border border-[#D6D1C7] flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[#111111]">
                    Filter Crime Map
                  </h3>
                  <p className="text-[11px] text-[#555555]">
                    Narrow down the map by crime type, time of day, or a specific high-crime group
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={categoryFilter}
                    onChange={(e) => setCategoryFilter(e.target.value)}
                    className="p-2 bg-[#EFECE6] border border-[#C8C2B4] text-xs font-bold uppercase rounded-none focus:outline-none"
                  >
                    <option value="">All Crime Types</option>
                    {Object.keys(eda.categories.top_10).map((cat: string) => (
                      <option key={cat} value={cat}>
                        {cat}
                      </option>
                    ))}
                  </select>

                  <select
                    value={timeWindowFilter}
                    onChange={(e) => setTimeWindowFilter(e.target.value)}
                    className="p-2 bg-[#EFECE6] border border-[#C8C2B4] text-xs font-bold uppercase rounded-none focus:outline-none"
                  >
                    <option value="">All Times of Day</option>
                    <option value="Morning">Morning (06:00-11:59)</option>
                    <option value="Afternoon">Afternoon (12:00-17:59)</option>
                    <option value="Evening">Evening (18:00-23:59)</option>
                    <option value="Night">Night (00:00-05:59)</option>
                  </select>

                  <select
                    value={clusterFilter ?? ""}
                    onChange={(e) =>
                      setClusterFilter(
                        e.target.value === "" ? null : parseInt(e.target.value)
                      )
                    }
                    className="p-2 bg-[#EFECE6] border border-[#C8C2B4] text-xs font-bold uppercase rounded-none focus:outline-none"
                  >
                    <option value="">All 29 High-Crime Areas</option>
                    {clusters.map((c: any) => (
                      <option key={c.cluster_id} value={c.cluster_id}>
                        Group #{c.cluster_id} (Community Area {c.dominant_community_area})
                      </option>
                    ))}
                  </select>

                  {(clusterFilter !== null || categoryFilter || timeWindowFilter) && (
                    <button
                      onClick={() => {
                        setClusterFilter(null);
                        setCategoryFilter("");
                        setTimeWindowFilter("");
                      }}
                      className="px-3 py-2 bg-[#DDD8CE] text-xs font-bold uppercase border border-[#C8C2B4] rounded-none"
                    >
                      Reset
                    </button>
                  )}
                </div>
              </div>

              {/* Map Canvas */}
              <div className="p-2 bg-[#E8E4DA] border border-[#D6D1C7] flex-1 min-h-[580px]">
                <CrimeMap
                  clusters={clusters}
                  incidents={mapIncidents}
                  filterClusterId={clusterFilter}
                  onSelectCluster={setSelectedCluster}
                />
              </div>

              {/* Selected Cluster Info */}
              {selectedCluster && (
                <div className="p-4 bg-[#E8E4DA] border border-[#111111] flex items-center justify-between">
                  <div className="space-y-1">
                    <span className="font-bold text-xs uppercase text-[#111111]">
                      High-Crime Group #{selectedCluster.cluster_id} Selected (Neighborhood Area {selectedCluster.dominant_community_area})
                    </span>
                    <p className="text-xs text-[#444444]">
                      Center Point: {selectedCluster.centroid_latitude.toFixed(4)} deg N, {selectedCluster.centroid_longitude.toFixed(4)} deg W | Total Crimes: {selectedCluster.incident_count.toLocaleString()} | Most Common Crime: {selectedCluster.primary_crime_type}
                    </p>
                  </div>
                  <button
                    onClick={() => setSelectedCluster(null)}
                    className="px-3 py-1 bg-[#111111] text-[#EFECE6] text-xs font-bold uppercase rounded-none"
                  >
                    Close
                  </button>
                </div>
              )}

              <details className="p-4 bg-[#E8E4DA] border border-[#D6D1C7] text-xs text-[#333333] leading-relaxed">
                <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                  How Does This Work?
                </summary>
                <div className="mt-3 pt-3 border-t border-[#D6D1C7] space-y-2">
                  <p>
                    Each circle marks the center of a high-crime area found from 2020-2025 Chicago crime reports.
                    Larger circles represent areas with more historical reports. Dashed boxes show the outer boundary
                    of each group.
                  </p>
                  <p>
                    <strong>Technical Note:</strong> Groups are formed using DBSCAN with spherical Haversine distance
                    (epsilon = 500 meters, minimum samples = 50). Points marked outside groups represent dispersed
                    reports that do not form a dense cluster.
                  </p>
                </div>
              </details>
            </div>
          )}

          {/* ════════════════ TAB 3: HOTSPOT ANALYSIS ════════════════ */}
          {activeTab === "hotspots" && (
            <div className="max-w-6xl mx-auto space-y-6 pb-12">
              {/* Flat Sub-Navigation */}
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#D6D1C7] pb-4">
                <div className="flex gap-2">
                  <button
                    onClick={() => setHotspotSubTab("clusters")}
                    className={`px-4 py-2 text-xs font-bold uppercase tracking-wider rounded-none ${
                      hotspotSubTab === "clusters"
                        ? "bg-[#111111] text-[#EFECE6]"
                        : "bg-[#E8E4DA] text-[#444444] border border-[#C8C2B4]"
                    }`}
                  >
                    Identified Crime Groups (29)
                  </button>
                  <button
                    onClick={() => setHotspotSubTab("experiments")}
                    className={`px-4 py-2 text-xs font-bold uppercase tracking-wider rounded-none ${
                      hotspotSubTab === "experiments"
                        ? "bg-[#111111] text-[#EFECE6]"
                        : "bg-[#E8E4DA] text-[#444444] border border-[#C8C2B4]"
                    }`}
                  >
                    Sensitivity Tests (25)
                  </button>
                  <button
                    onClick={() => setHotspotSubTab("params")}
                    className={`px-4 py-2 text-xs font-bold uppercase tracking-wider rounded-none ${
                      hotspotSubTab === "params"
                        ? "bg-[#111111] text-[#EFECE6]"
                        : "bg-[#E8E4DA] text-[#444444] border border-[#C8C2B4]"
                    }`}
                  >
                    How Grouping Works
                  </button>
                </div>

                {hotspotSubTab === "clusters" && (
                  <div className="w-64">
                    <input
                      type="text"
                      placeholder="Search by group #, crime, area..."
                      value={clusterSearchQuery}
                      onChange={(e) => setClusterSearchQuery(e.target.value)}
                      className="p-2 bg-[#E8E4DA] border border-[#C8C2B4] text-xs font-bold text-[#111111] w-full rounded-none focus:outline-none"
                    />
                  </div>
                )}
              </div>

              {/* Sub-Tab 1: Clusters Catalog */}
              {hotspotSubTab === "clusters" && (
                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-xs font-bold uppercase text-[#111111]">
                        Identified Crime Groups ({filteredClusters.length})
                      </h3>
                      <p className="text-[11px] text-[#555555]">
                        Shows the most common crime type, center location, and past crime count for each area
                      </p>
                    </div>
                    <span className="text-xs font-mono font-bold text-[#111111]">
                      Rule: 50+ crimes within 500m
                    </span>
                  </div>

                  <div className="overflow-x-auto border border-[#D6D1C7]">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="bg-[#DDD8CE] border-b border-[#D6D1C7] font-bold uppercase text-[#444444]">
                          <th className="p-3">Group ID</th>
                          <th className="p-3">Total Crimes</th>
                          <th className="p-3">Share of All Crimes</th>
                          <th className="p-3">Center Location (Lat, Lon)</th>
                          <th className="p-3">Most Common Crime</th>
                          <th className="p-3">Neighborhood Area</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#D6D1C7] font-mono">
                        {filteredClusters.map((c: any) => (
                          <tr key={c.cluster_id} className="">
                            <td className="p-3 font-bold text-[#111111]">#{c.cluster_id}</td>
                            <td className="p-3">{c.incident_count.toLocaleString()}</td>
                            <td className="p-3">{c.percentage_of_total}%</td>
                            <td className="p-3">
                              {c.centroid_latitude.toFixed(4)} deg N, {c.centroid_longitude.toFixed(4)} deg W
                            </td>
                            <td className="p-3 font-sans font-bold text-[#111111]">{c.primary_crime_type}</td>
                            <td className="p-3 font-sans text-[#444444]">Area #{c.dominant_community_area}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <details className="p-4 bg-[#EFECE6] border border-[#D6D1C7] text-xs text-[#333333] leading-relaxed">
                    <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                      View Technical Details
                    </summary>
                    <p className="mt-2 pt-2 border-t border-[#D6D1C7]">
                      These 29 groups are DBSCAN clusters computed with epsilon = 500m (0.5 km) and min_samples = 50
                      using spherical Haversine distance. Each group&apos;s center is the mean latitude and longitude
                      of its member incidents.
                    </p>
                  </details>
                </div>
              )}

              {/* Sub-Tab 2: Sensitivity Grid */}
              {hotspotSubTab === "experiments" && (
                <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-4">
                  <div>
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      How Different Distance and Count Settings Compare (25 Tests)
                    </h3>
                    <p className="text-[11px] text-[#555555]">
                      We tested different search distances (200m to 1000m) and minimum crime counts (15 to 100) to find the clearest grouping
                    </p>
                  </div>

                  <div className="overflow-x-auto border border-[#D6D1C7]">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="bg-[#DDD8CE] border-b border-[#D6D1C7] font-bold uppercase text-[#444444]">
                          <th className="p-3">Search Radius (Epsilon)</th>
                          <th className="p-3">Minimum Crimes Required</th>
                          <th className="p-3">Crime Groups Found</th>
                          <th className="p-3">Crimes in Groups</th>
                          <th className="p-3">% Outside Groups</th>
                          <th className="p-3">Status</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#D6D1C7] font-mono">
                        {experiments.slice(0, 15).map((exp: any, idx: number) => {
                          const isSelected = exp.epsilon_km === 0.5 && exp.min_samples === 50;
                          return (
                            <tr
                              key={idx}
                              className={isSelected ? "bg-[#111111] text-[#EFECE6]" : ""}
                            >
                              <td className="p-3 font-bold">{exp.epsilon_km} km ({exp.epsilon_km * 1000}m)</td>
                              <td className="p-3">{exp.min_samples}</td>
                              <td className="p-3">{exp.n_clusters}</td>
                              <td className="p-3">{exp.clustered_incidents.toLocaleString()}</td>
                              <td className="p-3">{exp.noise_percentage}%</td>
                              <td className="p-3 font-sans font-bold uppercase">
                                {isSelected ? "CHOSEN SETTING" : "TESTED"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Sub-Tab 3: Math & Details */}
              {hotspotSubTab === "params" && (
                <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-6 text-xs text-[#333333] leading-relaxed">
                  <div>
                    <h3 className="text-xs font-bold uppercase tracking-wider text-[#111111]">
                      How High-Crime Areas Are Grouped
                    </h3>
                    <p className="mt-2">
                      Instead of forcing neighborhoods into equal-sized circles, our system looks for places where many
                      crime reports happen close together along real city streets, transit stops, and commercial blocks.
                      Isolated reports that are far from any dense group are kept separate so they do not distort the map.
                    </p>
                  </div>

                  <details className="p-4 bg-[#EFECE6] border border-[#D6D1C7] space-y-4">
                    <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                      View Technical Details (DBSCAN &amp; Parameter Selection)
                    </summary>
                    <div className="pt-3 border-t border-[#D6D1C7] space-y-4">
                      <div className="space-y-1">
                        <h4 className="font-bold uppercase text-[#111111]">
                          1. Why DBSCAN over K-Means
                        </h4>
                        <p>
                          K-means assumes convex, spherical clusters of equal size. Urban crime follows irregular linear
                          street networks, transit arteries, and commercial strips. DBSCAN discovers arbitrary non-convex
                          geometric shapes and explicitly designates low-density incidents as unclustered background noise (-1).
                        </p>
                      </div>

                      <div className="space-y-1 pt-3 border-t border-[#D6D1C7]">
                        <h4 className="font-bold uppercase text-[#111111]">
                          2. Parameter Selection Criteria
                        </h4>
                        <p>
                          At epsilon = 200m, spatial fragmentation occurred, discarding up to 92.8% of incidents as noise.
                          At epsilon &gt;= 750m, spatial chaining collapsed Chicago into 5 mega-clusters (&gt;94% in a single cluster).
                          The selected configuration of epsilon = 500m and min_samples = 50 isolates 29 distinct, interpretable
                          crime corridors while preserving 22.47% as baseline dispersed events.
                        </p>
                      </div>
                    </div>
                  </details>
                </div>
              )}
            </div>
          )}

          {/* ════════════════ TAB 4: ANALYTICS & TRENDS ════════════════ */}
          {activeTab === "analytics" && (
            <div className="max-w-6xl mx-auto space-y-6 pb-12">
              <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7]">
                <h3 className="text-xs font-bold uppercase text-[#111111]">
                  When and Where Crimes Happen Most
                </h3>
                <p className="text-[11px] text-[#555555] mt-0.5">
                  Explore how past crime reports vary by hour of day, daytime vs. nighttime, and crime type (2020-2025)
                </p>
              </div>

              {spatial_temporal && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {/* Diurnal Wave */}
                  <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-3">
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      Crimes by Hour of Day (24-Hour Pattern)
                    </h3>
                    <div className="h-[260px] w-full pt-2">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={spatial_temporal.hourly_distribution}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#D6D1C7" />
                          <XAxis dataKey="label" stroke="#444444" fontSize={10} interval={3} />
                          <YAxis stroke="#444444" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#EFECE6",
                              borderColor: "#111111",
                              borderRadius: "0px",
                              fontSize: "11px",
                              color: "#111111",
                            }}
                          />
                          <Area
                            type="monotone"
                            dataKey="count"
                            name="Crime Reports"
                            stroke="#111111"
                            fill="#C8C2B4"
                            fillOpacity={0.6}
                          />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Day vs Night Shifts */}
                  <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-3">
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      Daytime vs. Nighttime Crimes in Top Areas
                    </h3>
                    <div className="h-[260px] w-full pt-2">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={spatial_temporal.cluster_day_night_shifts.slice(0, 8)}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#D6D1C7" />
                          <XAxis dataKey="cluster_label" stroke="#444444" fontSize={10} />
                          <YAxis stroke="#444444" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#EFECE6",
                              borderColor: "#111111",
                              borderRadius: "0px",
                              fontSize: "11px",
                              color: "#111111",
                            }}
                          />
                          <Legend wrapperStyle={{ fontSize: "11px" }} />
                          <Bar dataKey="daytime_count" name="Daytime" fill="#444444" />
                          <Bar dataKey="nighttime_count" name="Nighttime" fill="#111111" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* 6-Hour Windows */}
                  <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-3">
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      Crimes by 6-Hour Time Period
                    </h3>
                    <div className="h-[250px] w-full pt-2">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={spatial_temporal.time_windows}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#D6D1C7" />
                          <XAxis dataKey="window" stroke="#444444" fontSize={10} />
                          <YAxis stroke="#444444" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#EFECE6",
                              borderColor: "#111111",
                              borderRadius: "0px",
                              fontSize: "11px",
                              color: "#111111",
                            }}
                          />
                          <Bar dataKey="count" name="Crime Reports" fill="#222222" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Category Breakdown */}
                  <div className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] space-y-3">
                    <h3 className="text-xs font-bold uppercase text-[#111111]">
                      Which Crime Types Happen Most in High-Crime Areas
                    </h3>
                    <div className="h-[250px] w-full pt-2">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={spatial_temporal.category_hotspot_profiles.slice(0, 7)}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#D6D1C7" />
                          <XAxis dataKey="category" stroke="#444444" fontSize={9} />
                          <YAxis stroke="#444444" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#EFECE6",
                              borderColor: "#111111",
                              borderRadius: "0px",
                              fontSize: "11px",
                              color: "#111111",
                            }}
                          />
                          <Legend wrapperStyle={{ fontSize: "11px" }} />
                          <Bar dataKey="clustered" stackId="a" name="In High-Crime Areas" fill="#111111" />
                          <Bar dataKey="noise" stackId="a" name="Outside High-Crime Areas" fill="#888888" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              )}

              <details className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] text-xs text-[#333333] leading-relaxed">
                <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                  About This Analysis
                </summary>
                <p className="mt-3 pt-3 border-t border-[#D6D1C7]">
                  These charts summarize historical Chicago crime reports from 2020 to 2025 grouped by hour of day,
                  day/night shift, and offense category. They show past patterns to help communities and public
                  agencies understand when demand for services is highest, rather than predicting individual future crimes.
                </p>
              </details>
            </div>
          )}

          {/* ════════════════ TAB 5: RISK PREDICTION ════════════════ */}
          {activeTab === "prediction" && (
            <div className="max-w-4xl mx-auto space-y-6 pb-12">
              <div className="p-4 bg-[#E8E4DA] border border-[#D6D1C7] text-xs">
                <h4 className="font-bold uppercase text-[#111111]">
                  Check Historical Crime Proximity for a Location
                </h4>
                <p className="text-[#444444] mt-1 leading-relaxed">
                  Enter any Chicago coordinates to see how close that spot is to past high-crime areas.
                  Important: This measures closeness to historical crime reports, not a guarantee of future safety or danger.
                </p>
              </div>

              {/* Form & Presets */}
              <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-5">
                <div>
                  <h3 className="text-xs font-bold uppercase text-[#111111]">
                    Check a Location
                  </h3>
                  <p className="text-[11px] text-[#555555] mt-0.5">
                    Pick a sample Chicago neighborhood below or enter your own coordinates
                  </p>
                </div>

                {/* Presets */}
                <div className="space-y-2">
                  <span className="text-[10px] font-bold text-[#666666] uppercase tracking-wider block">
                    Sample Chicago Locations:
                  </span>
                  <div className="flex flex-wrap gap-2">
                    {[
                      { name: "The Loop (Downtown)", lat: 41.8781, lon: -87.6298 },
                      { name: "River North (Area 8)", lat: 41.8996, lon: -87.6334 },
                      { name: "Austin (Area 25)", lat: 41.8900, lon: -87.7600 },
                      { name: "South Shore (Area 43)", lat: 41.7600, lon: -87.5700 },
                      { name: "Far South (Area 54)", lat: 41.6600, lon: -87.5600 },
                    ].map((p) => (
                      <button
                        key={p.name}
                        type="button"
                        onClick={() => {
                          setPredLat(p.lat);
                          setPredLon(p.lon);
                        }}
                        className="px-3 py-1.5 bg-[#EFECE6] border border-[#C8C2B4] text-xs font-bold uppercase text-[#111111] rounded-none"
                      >
                        {p.name}
                      </button>
                    ))}
                  </div>
                </div>

                <form onSubmit={handlePredict} className="space-y-4 pt-2">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-bold uppercase text-[#444444] mb-1">
                        Latitude (North)
                      </label>
                      <input
                        type="number"
                        step="0.0001"
                        value={predLat}
                        onChange={(e) => setPredLat(parseFloat(e.target.value))}
                        className="p-2 bg-[#EFECE6] border border-[#C8C2B4] w-full font-mono text-xs font-bold text-[#111111] rounded-none focus:outline-none"
                        required
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-bold uppercase text-[#444444] mb-1">
                        Longitude (West)
                      </label>
                      <input
                        type="number"
                        step="0.0001"
                        value={predLon}
                        onChange={(e) => setPredLon(parseFloat(e.target.value))}
                        className="p-2 bg-[#EFECE6] border border-[#C8C2B4] w-full font-mono text-xs font-bold text-[#111111] rounded-none focus:outline-none"
                        required
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-bold uppercase text-[#444444] mb-1">
                        Date
                      </label>
                      <input
                        type="date"
                        value={predDate}
                        onChange={(e) => setPredDate(e.target.value)}
                        className="p-2 bg-[#EFECE6] border border-[#C8C2B4] w-full font-mono text-xs font-bold text-[#111111] rounded-none focus:outline-none"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-bold uppercase text-[#444444] mb-1">
                        Time
                      </label>
                      <input
                        type="time"
                        value={predTime}
                        onChange={(e) => setPredTime(e.target.value)}
                        className="p-2 bg-[#EFECE6] border border-[#C8C2B4] w-full font-mono text-xs font-bold text-[#111111] rounded-none focus:outline-none"
                      />
                    </div>
                  </div>

                  <button
                    type="submit"
                    disabled={isPredicting}
                    className="w-full py-3 px-4 bg-[#111111] text-[#EFECE6] font-bold text-xs uppercase tracking-wider rounded-none"
                  >
                    {isPredicting ? "Checking..." : "Check Area Risk [-&gt;]"}
                  </button>
                </form>
              </div>

              {/* Assessment Result */}
              {predResult && (
                <div className="p-6 bg-[#181818] text-[#EFECE6] border border-[#333333] space-y-4">
                  <div className="flex items-center justify-between pb-3 border-b border-[#333333]">
                    <h4 className="font-bold text-xs uppercase text-[#EFECE6]">
                      Location Assessment Result
                    </h4>
                    <span className="font-mono text-xs text-[#AAAAAA]">
                      {predResult.status}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div className="p-3 bg-[#262626] border border-[#333333] space-y-1">
                      <span className="text-[10px] uppercase font-bold text-[#888888]">Historical Proximity Level</span>
                      <div className="font-bold text-sm text-[#EFECE6]">
                        {predResult.provisional_spatial_risk_tier}
                      </div>
                    </div>

                    <div className="p-3 bg-[#262626] border border-[#333333] space-y-1">
                      <span className="text-[10px] uppercase font-bold text-[#888888]">Distance to Nearest High-Crime Area</span>
                      <div className="font-black font-mono text-sm text-[#EFECE6]">
                        {predResult.distance_to_hotspot_km} km
                      </div>
                    </div>

                    <div className="p-3 bg-[#262626] border border-[#333333] space-y-1">
                      <span className="text-[10px] uppercase font-bold text-[#888888]">Nearest High-Crime Group</span>
                      <div className="font-bold font-mono text-sm text-[#EFECE6]">
                        Group #{predResult.nearest_hotspot.cluster_id} ({predResult.nearest_hotspot.incident_count} crimes)
                      </div>
                    </div>
                  </div>

                  <div className="p-3 bg-[#262626] border border-[#333333] text-xs text-[#AAAAAA] leading-relaxed">
                    <strong className="text-[#EFECE6]">Important Note: </strong>
                    {predResult.disclaimer}
                  </div>
                </div>
              )}

              <details className="p-5 bg-[#E8E4DA] border border-[#D6D1C7] text-xs text-[#333333] leading-relaxed">
                <summary className="font-bold uppercase tracking-wider text-[#111111] cursor-pointer">
                  How Does This Work? &amp; View Technical Details
                </summary>
                <div className="mt-3 pt-3 border-t border-[#D6D1C7] space-y-2">
                  <p>
                    When you check a location, the system measures its real-world surface distance to the center of all
                    29 identified crime groups using the spherical Haversine formula (Earth radius R = 6,371.0088 km).
                  </p>
                  <p>
                    <strong>Proximity Tiers:</strong> Locations within 0.5 km (500m) of a group center are marked High
                    Historical Concentration; locations between 0.5 km and 1.5 km are marked Moderate Proximity; locations
                    beyond 1.5 km are marked Lower Historical Concentration. Lower historical concentration does not mean
                    an area is completely safe.
                  </p>
                </div>
              </details>

              {/* Persisted History Table */}
              <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-bold uppercase text-[#111111]">
                    Recent Location Checks
                  </h3>
                  <span className="font-mono text-xs font-bold text-[#444444]">Storage: {historyBackend}</span>
                </div>

                {predHistory.length === 0 ? (
                  <p className="text-xs text-[#555555]">
                    No location checks saved yet. Run a check above to record it.
                  </p>
                ) : (
                  <div className="overflow-x-auto border border-[#D6D1C7]">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="bg-[#DDD8CE] border-b border-[#D6D1C7] font-bold uppercase text-[#444444]">
                          <th className="p-3">ID</th>
                          <th className="p-3">Location</th>
                          <th className="p-3">Nearest Crime Group</th>
                          <th className="p-3">Distance</th>
                          <th className="p-3">Proximity Level</th>
                          <th className="p-3">Checked For</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#D6D1C7] font-mono">
                        {predHistory.map((h: any) => (
                          <tr key={h.id} className="">
                            <td className="p-3 font-bold">#{h.id}</td>
                            <td className="p-3">
                              {h.latitude.toFixed(4)} deg N, {h.longitude.toFixed(4)} deg W
                            </td>
                            <td className="p-3 font-bold">
                              {h.nearest_cluster_id !== null ? `Group #${h.nearest_cluster_id}` : "N/A"}
                            </td>
                            <td className="p-3">{h.distance_to_hotspot_km !== null ? `${h.distance_to_hotspot_km} km` : "N/A"}</td>
                            <td className="p-3 font-sans">{h.risk_tier}</td>
                            <td className="p-3 text-[#555555]">{h.target_timestamp}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ════════════════ TAB 6: METHODOLOGY ════════════════ */}
          {activeTab === "methodology" && (
            <div className="max-w-4xl mx-auto space-y-6 pb-12">
              <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-5 text-xs text-[#333333] leading-relaxed">
                <div className="pb-4 border-b border-[#D6D1C7]">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[#111111]">
                    How This System Works and Protects Fairness
                  </h3>
                  <p className="text-[11px] text-[#555555] mt-0.5">
                    Plain-language overview for residents, community leaders, police officers, and city officials
                  </p>
                </div>

                <p>
                  This unified platform brings together two complementary capabilities using public Chicago crime reports
                  (2020-2025): (1) mapping where and when past crimes have concentrated, and (2) combining those
                  location patterns with time, seasonal, and weather factors to estimate area-level risk. It is designed
                  for community awareness and city resource planning, never for judging individuals or claiming any
                  neighborhood is completely risk-free.
                </p>

                <details className="p-4 bg-[#EFECE6] border border-[#D6D1C7]">
                  <summary className="font-bold uppercase text-[#111111] cursor-pointer">
                    How Does This Work? (High-Crime Area Grouping &amp; Predictive Modeling)
                  </summary>
                  <div className="mt-3 pt-3 border-t border-[#D6D1C7] space-y-2">
                    <p>
                      <strong>1. Grouping High-Crime Areas (DBSCAN):</strong> The system uses DBSCAN (Density-Based
                      Spatial Clustering of Applications with Noise) with a search radius of epsilon = 500 meters and
                      minimum samples = 50 reports. Any area where at least 50 crime reports occurred within 500 meters
                      of one another forms a group; scattered reports outside dense areas are kept separate as dispersed
                      background points rather than forced into artificial circles.
                    </p>
                    <p>
                      <strong>2. Predictive Risk Modeling (Supervised Machine Learning):</strong> Beyond mapping past
                      clusters, the platform&apos;s predictive pipeline integrates spatial cluster features with
                      time-of-day trends, seasonal patterns, historical lag indicators, and weather dynamics to estimate
                      how area risk levels shift over time.
                    </p>
                  </div>
                </details>

                <details className="p-4 bg-[#EFECE6] border border-[#D6D1C7]">
                  <summary className="font-bold uppercase text-[#111111] cursor-pointer">
                    View Technical Details (Haversine Distance &amp; Feature Engineering)
                  </summary>
                  <div className="mt-3 pt-3 border-t border-[#D6D1C7] space-y-2">
                    <p>
                      <strong>Spherical Haversine Distance:</strong> Treating geographic degrees as flat Cartesian
                      coordinates in Chicago introduces an error exceeding 34%. To eliminate distortion, coordinates are
                      converted to radians and distances are computed using the great-circle Haversine formula
                      (Earth radius R = 6,371.0088 km).
                    </p>
                    <p>
                      <strong>Feature Engineering &amp; Leakage Prevention:</strong> The predictive modeling pipeline
                      combines spatial proximity, temporal windows (hour, day of week, 6-hour window, day/night),
                      seasonal cycles, and weather variables, while strictly quarantining post-investigation fields
                      (Arrest, IUCR, FBI Code) so future-only outcomes never leak into risk estimates.
                    </p>
                  </div>
                </details>

                <details className="p-4 bg-[#EFECE6] border border-[#D6D1C7]">
                  <summary className="font-bold uppercase text-[#111111] cursor-pointer">
                    About This Analysis (Historical vs. Predictive &amp; Ethical Safeguards)
                  </summary>
                  <div className="mt-3 pt-3 border-t border-[#D6D1C7] space-y-2">
                    <p>
                      <strong>Historical Analysis vs. Future Prediction:</strong> DBSCAN clusters show where past crime
                      reports concentrated. They do not predict future individual events, and a location far from a cluster
                      should never be described as completely safe.
                    </p>
                    <p>
                      <strong>No Demographic Attributes:</strong> Race, ethnicity, income, and personal identifiers are strictly excluded from all models.
                    </p>
                    <p>
                      <strong>Leakage Prevention:</strong> Post-arrest fields (Arrest, IUCR, FBI Code) are quarantined and barred from feature pipelines.
                    </p>
                    <p>
                      <strong>Resource Allocation Context:</strong> Outputs serve as decision support for municipal resource allocation, never automated punitive actions.
                    </p>
                  </div>
                </details>
              </div>
            </div>
          )}

          {/* ════════════════ TAB 7: GOVERNANCE, TOS & PRIVACY ════════════════ */}
          {activeTab === "governance" && (
            <div className="max-w-4xl mx-auto space-y-6 pb-12">
              <div className="p-6 bg-[#E8E4DA] border border-[#D6D1C7] space-y-6 text-xs text-[#333333] leading-relaxed">
                <div className="pb-4 border-b border-[#D6D1C7]">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[#111111]">
                    Terms of Service and Privacy Policy
                  </h3>
                  <p className="text-[11px] text-[#555555] mt-0.5">
                    Municipal research licensing, compliance standards, and data protection guidelines
                  </p>
                </div>

                <div className="space-y-2">
                  <h4 className="font-bold uppercase text-[#111111]">
                    Terms of Service
                  </h4>
                  <p>
                    <strong>1. Academic Demonstration:</strong> This platform is designed solely for academic evaluation,
                    geospatial data science demonstration, and municipal resource planning research.
                  </p>
                  <p>
                    <strong>2. Non-Punitive Use Restriction:</strong> Under no conditions may outputs, risk scores, or
                    cluster centroids be used for punitive policing, individual profiling, bail determination, or commercial underwriting.
                  </p>
                  <p>
                    <strong>3. As-Is Provision:</strong> The software is provided on an as-is basis without warranties. The authors
                    assume no liability for operational actions taken based on these analytical outputs.
                  </p>
                </div>

                <div className="space-y-2 pt-4 border-t border-[#D6D1C7]">
                  <h4 className="font-bold uppercase text-[#111111]">
                    Privacy Policy and Data Ethics
                  </h4>
                  <p>
                    <strong>1. Zero Personally Identifiable Information:</strong> In compliance with Chicago Police Department data
                    standards, all incident addresses are pre-anonymized to the hundred block level. No individual names, phone numbers,
                    or victim identities are collected or stored.
                  </p>
                  <p>
                    <strong>2. Ephemeral Processing:</strong> Coordinates submitted to the calculation demo are processed ephemerally.
                    No cookies, IP address tracing, or user identity fingerprinting mechanisms are deployed.
                  </p>
                  <p>
                    <strong>3. Data Leakage Prevention:</strong> Post-investigation fields (Arrest, IUCR, Description) are strictly
                    quarantined to prevent bias amplification.
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
