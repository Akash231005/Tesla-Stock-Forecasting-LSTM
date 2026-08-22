import { useEffect, useState } from "react";
import { getWalkForward } from "../services/api";
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid } from 'recharts';
import { Target } from "lucide-react";

export default function WalkForward() {
    const [data, setData] = useState<any[]>([]);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        async function load() {
            try {
                const wf = await getWalkForward();
                setData(wf);
            } catch (err) {
                console.error(err);
            } finally {
                setLoading(false);
            }
        }
        load();
    }, []);

    if (loading) return <div className="p-8 text-center text-muted animate-pulse">Running walk-forward evaluation...</div>;
    if (!data || data.length === 0) return <div className="p-8 text-center text-muted">No walk-forward validation data available</div>;

    return (
        <div className="space-y-6 fade-in h-screen">
            <div>
                <h1 className="text-2xl font-bold">Walk-Forward Validation</h1>
                <p className="text-muted text-sm mt-1">Assessing model robustness over sequential, non-overlapping historical segments.</p>
            </div>

            <div className="bg-surface border border-border p-5 rounded-xl">
                <h3 className="text-lg font-bold mb-4 flex items-center gap-2">
                    <Target size={20} className="text-amber-500" /> Error Stability by Fold
                </h3>

                <div className="h-[300px] w-full mb-6">
                    <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={data} margin={{ top: 10, right: 30, left: 10, bottom: 0 }}>
                            <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#27272a" />
                            <XAxis dataKey="Fold" tick={{ fill: '#a1a1aa', fontSize: 12 }} />
                            <YAxis domain={['auto', 'auto']} tick={{ fill: '#a1a1aa', fontSize: 12 }} tickLine={false} axisLine={false} />
                            <Tooltip
                                contentStyle={{ backgroundColor: '#18181b', border: '1px solid #27272a', borderRadius: '8px' }}
                                itemStyle={{ color: '#fff' }}
                            />
                            <Line type="monotone" dataKey="RMSE" stroke="#10b981" strokeWidth={3} dot={{ r: 5, fill: '#10b981', strokeWidth: 0 }} activeDot={{ r: 7 }} />
                            <Line type="monotone" dataKey="MAE" stroke="#3b82f6" strokeWidth={2} dot={{ r: 4, fill: '#3b82f6', strokeWidth: 0 }} />
                        </LineChart>
                    </ResponsiveContainer>
                </div>

                <div className="bg-zinc-900 border border-zinc-800 rounded-lg overflow-hidden">
                    <table className="w-full text-sm text-left">
                        <thead className="text-xs text-zinc-400 bg-zinc-900/80 uppercase border-b border-border">
                            <tr>
                                <th className="px-6 py-3 font-semibold">Fold</th>
                                <th className="px-6 py-3 font-semibold">RMSE</th>
                                <th className="px-6 py-3 font-semibold">MAE</th>
                            </tr>
                        </thead>
                        <tbody>
                            {data.map((row) => (
                                <tr key={row.Fold} className="border-b border-border/50 hover:bg-zinc-800/30">
                                    <td className="px-6 py-3 font-medium text-white">Fold {row.Fold}</td>
                                    <td className="px-6 py-3 font-mono">{row.RMSE.toFixed(3)}</td>
                                    <td className="px-6 py-3 font-mono">{row.MAE.toFixed(3)}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            </div>

            <div className="bg-zinc-900 border border-zinc-800 p-5 rounded-xl text-sm text-zinc-400">
                <p><strong>Why Walk-Forward?</strong> Because time-series data is sequential, standard K-Fold cross validation causes data leakage (predicting the past using future context). Walk-forward validation anchors the training window and expands it forwards iteratively, ensuring the model is evaluated strictly on unseen future segments at each step.</p>
            </div>
        </div>
    );
}
