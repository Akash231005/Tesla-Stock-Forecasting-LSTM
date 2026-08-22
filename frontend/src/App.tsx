import { BrowserRouter, Routes, Route, NavLink } from "react-router-dom";
import { LayoutDashboard, TrendingUp, Cpu, GitCompare, GitBranch, Target, BookOpen, AlertCircle, Info, Menu, X } from "lucide-react";
import { useState } from "react";
import Dashboard from "./pages/Dashboard";
import MarketAnalysis from "./pages/MarketAnalysis";
import Forecast from "./pages/Forecast";
import ModelComparison from "./pages/ModelComparison";
import Explainability from "./pages/Explainability";
import FinalModel from "./pages/FinalModel";
import ErrorAnalysis from "./pages/ErrorAnalysis";
import Methodology from "./pages/Methodology";
import LstmVsGru from "./pages/LstmVsGru";
import WalkForward from "./pages/WalkForward";

const navItems = [
    { path: "/", label: "Dashboard", icon: LayoutDashboard },
    { path: "/market", label: "Market Analysis", icon: TrendingUp },
    { path: "/forecast", label: "Forecast", icon: Target },
    { path: "/comparison", label: "Model Comparison", icon: GitCompare },
    { path: "/lstm-vs-gru", label: "LSTM vs GRU", icon: GitBranch },
    { path: "/final-model", label: "Final Model Details", icon: Cpu },
    { path: "/explainability", label: "Explainability", icon: BookOpen },
    { path: "/walk-forward", label: "Walk-Forward Eval", icon: TrendingUp },
    { path: "/errors", label: "Error Analysis", icon: AlertCircle },
    { path: "/methodology", label: "Methodology & About", icon: Info },
];

export default function App() {
    const [sidebarOpen, setSidebarOpen] = useState(false);

    return (
        <BrowserRouter>
            <div className="flex bg-background min-h-screen">
                {/* Mobile Sidebar Overlay */}
                {sidebarOpen && (
                    <div
                        className="fixed inset-0 bg-black/50 z-40 lg:hidden"
                        onClick={() => setSidebarOpen(false)}
                    />
                )}

                {/* Sidebar */}
                <div className={`
          fixed lg:static inset-y-0 left-0 z-50
          w-64 bg-surface border-r border-border
          transform transition-transform duration-200 ease-in-out
          ${sidebarOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"}
          flex flex-col
        `}>
                    <div className="p-6 border-b border-border flex items-center justify-between">
                        <div>
                            <h1 className="text-xl font-bold tracking-tight text-white">TESLA INTELLIGENCE</h1>
                            <p className="text-xs text-muted mt-1">AI-Powered Analytics</p>
                        </div>
                        <button className="lg:hidden text-zinc-400" onClick={() => setSidebarOpen(false)}>
                            <X size={20} />
                        </button>
                    </div>

                    <div className="flex-1 overflow-y-auto py-4">
                        <nav className="space-y-1 px-3">
                            {navItems.map((item) => (
                                <NavLink
                                    key={item.path}
                                    to={item.path}
                                    className={({ isActive }) => `
                    flex items-center gap-3 px-3 py-2.5 rounded-md text-sm font-medium transition-colors
                    ${isActive
                                            ? "bg-primary/10 text-primary"
                                            : "text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/50"}
                  `}
                                    onClick={() => setSidebarOpen(false)}
                                >
                                    <item.icon size={18} />
                                    {item.label}
                                </NavLink>
                            ))}
                        </nav>
                    </div>
                </div>

                {/* Main Content */}
                <div className="flex-1 flex flex-col min-w-0">
                    <header className="h-16 lg:hidden border-b border-border bg-surface flex items-center px-4">
                        <button onClick={() => setSidebarOpen(true)} className="text-zinc-400 hover:text-white">
                            <Menu size={24} />
                        </button>
                        <h1 className="ml-4 font-bold tracking-tight">TESLA INTELLIGENCE</h1>
                    </header>

                    <main className="flex-1 overflow-y-auto p-4 md:p-6 lg:p-8">
                        <Routes>
                            <Route path="/" element={<Dashboard />} />
                            <Route path="/market" element={<MarketAnalysis />} />
                            <Route path="/forecast" element={<Forecast />} />
                            <Route path="/comparison" element={<ModelComparison />} />
                            <Route path="/lstm-vs-gru" element={<LstmVsGru />} />
                            <Route path="/final-model" element={<FinalModel />} />
                            <Route path="/explainability" element={<Explainability />} />
                            <Route path="/walk-forward" element={<WalkForward />} />
                            <Route path="/errors" element={<ErrorAnalysis />} />
                            <Route path="/methodology" element={<Methodology />} />
                        </Routes>
                    </main>
                </div>
            </div>
        </BrowserRouter>
    );
}
