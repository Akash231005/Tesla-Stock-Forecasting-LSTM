import { useEffect, useState } from "react";
import { getModelComparison } from "../services/api";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend } from 'recharts';
import { Target, BarChart2, GitPullRequest } from "lucide-react";

export default function ModelComparison() {
    const [data, setData] = useState<any[]>([]);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        async function load() {
            try {
                const comp = await getModelComparison();
                setData(comp);
            } catch (err) {
                console.error(err);
            } finally {
                setLoading(false);
            }
        }
        load();
    }, []);

    if (loading) return <div className="p-8 text-center text-muted animate-pulse">Running evaluation comparison...</div>;
    if (!data || data.length === 0) return <div className="p-8 text-center text-muted">No comparison data available</div>;

    return (
        <div className="space-y-6 fade-in">
            <div>
                <h1 className="text-2xl font-bold">Model Performance Lab</h1>
                <p className="text-muted text-sm mt-1">Comparing traditional machine learning approaches against deep learning baselines.</p>
            </div>

            <div className="bg-surface border border-border rounded-xl overflow-hidden">
                <div className="overflow-x-auto">
                    <table className="w-full text-sm text-left">
                        <thead className="text-xs text-zinc-400 bg-zinc-900/50 uppercase border-b border-border">
                            <tr>
                                <th className="px-6 py-4 font-semibold">Model Name</th>
                                <th className="px-6 py-4 font-semibold">Type</th>
                                <th className="px-6 py-4 font-semibold">Validation RMSE</th>
                                <th className="px-6 py-4 font-semibold">Validation MAE</th>
                                <th className="px-6 py-4 font-semibold">Validation R²</th>
                            </tr>
                        </thead>
                        <tbody>
                            {[...data].sort((a, b) => a.RMSE - b.RMSE).map((row, i) => (
                                <tr key={row.model} className={`border-b border-zinc-800/50 hover:bg-zinc-800/20 ${i === 0 ? 'bg-primary/5' : ''}`}>
                                    <td className="px-6 py-4 font-medium flex items-center gap-2">
                                        {i === 0 && <span className="flex items-center justify-center w-5 h-5 rounded-full bg-primary/20 text-primary text-xs mr-1">★</span>}
                                        <span className={i === 0 ? "text-primary" : "text-zinc-100"}>{row.model}</span>
                                    </td>
                                    <td className="px-6 py-4 text-zinc-400">
                                        <span className={`px-2 py-1 rounded text-xs ${row.type.includes("Deep") ? 'bg-blue-500/10 text-blue-400' : 'bg-slate-500/10 text-slate-400'}`}>
                                            {row.type}
                                        </span>
                                    </td>
                                    <td className={`px-6 py-4 font-mono ${i === 0 ? "text-primary font-bold" : ""}`}>{row.RMSE.toFixed(3)}</td>
                                    <td className={`px-6 py-4 font-mono`}>{row.MAE.toFixed(3)}</td>
                                    <td className={`px-6 py-4 font-mono`}>{row.R2.toFixed(3)}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mt-6">
                <div className="bg-surface border border-border p-5 rounded-xl">
                    <h3 className="text-sm font-semibold mb-6 flex items-center gap-2 text-zinc-300">
                        <Target size={16} /> Root Mean Squared Error (Lower is Better)
                    </h3>
                    <div className="h-64">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart layout="vertical" data={data} margin={{ top: 0, right: 30, left: 40, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false} stroke="#27272a" />
                                <XAxis type="number" stroke="#a1a1aa" fontSize={12} domain={[0, 'dataMax + 2']} />
                                <YAxis dataKey="model" type="category" stroke="#a1a1aa" fontSize={11} width={120} tickLine={false} />
                                <Tooltip
                                    cursor={{ fill: '#27272a' }}
                                    contentStyle={{ backgroundColor: '#18181b', border: '1px solid #27272a', borderRadius: '8px' }}
                                />
                                <Bar dataKey="RMSE" fill="#10b981" barSize={20} radius={[0, 4, 4, 0]} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>

                <div className="bg-surface border border-border p-5 rounded-xl">
                    <h3 className="text-sm font-semibold mb-6 flex items-center gap-2 text-zinc-300">
                        <GitPullRequest size={16} /> Mean Absolute Error (Lower is Better)
                    </h3>
                    <div className="h-64">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart layout="vertical" data={data} margin={{ top: 0, right: 30, left: 40, bottom: 0 }}>
                                <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false} stroke="#27272a" />
                                <XAxis type="number" stroke="#a1a1aa" fontSize={12} domain={[0, 'auto']} />
                                <YAxis dataKey="model" type="category" stroke="#a1a1aa" fontSize={11} width={120} tickLine={false} />
                                <Tooltip
                                    cursor={{ fill: '#27272a' }}
                                    contentStyle={{ backgroundColor: '#18181b', border: '1px solid #27272a', borderRadius: '8px' }}
                                />
                                <Bar dataKey="MAE" fill="#3b82f6" barSize={20} radius={[0, 4, 4, 0]} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                </div>
            </div>

            <div className="bg-blue-500/5 border border-blue-500/20 p-5 rounded-xl flex gap-3 text-sm text-blue-200">
                <BarChart2 className="shrink-0 text-blue-400" size={20} />
                <p>RMSE penalizes larger errors more heavily than MAE. In financial forecasting, a large unexpected miss can be very costly, making RMSE a critical evaluation metric for risk-sensitive models. Note that while absolute lowest RMSE is preferred, it doesn't always guarantee absolute predictive safety.</p>
            </div>
        </div>
    );
}
