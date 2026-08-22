import { useEffect, useState } from "react";
import { getExplainability } from "../services/api";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid } from 'recharts';
import { BookOpen, HelpCircle } from "lucide-react";

export default function Explainability() {
    const [data, setData] = useState<any[]>([]);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        async function load() {
            try {
                const expl = await getExplainability();
                setData(expl.slice(0, 15)); // Show top 15 features for UI clarity
            } catch (err) {
                console.error(err);
            } finally {
                setLoading(false);
            }
        }
        load();
    }, []);

    if (loading) return <div className="p-8 text-center text-muted animate-pulse">Running explainability evaluation...</div>;
    if (!data || data.length === 0) return <div className="p-8 text-center text-muted">No explainability data available</div>;

    return (
        <div className="space-y-6 fade-in">
            <div>
                <h1 className="text-2xl font-bold">Why did the model predict this?</h1>
                <p className="text-muted text-sm mt-1">Derived from Random Forest Permutation / Default Importances. Showing the top 15 variables impacting the forecast.</p>
            </div>

            <div className="bg-surface border border-border p-5 rounded-xl">
                <h3 className="text-lg font-bold mb-6 flex items-center gap-2">
                    <HelpCircle size={20} className="text-primary" /> Feature Importance Distribution
                </h3>

                <div className="h-[500px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                        <BarChart layout="vertical" data={data} margin={{ top: 0, right: 30, left: 60, bottom: 0 }}>
                            <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false} stroke="#27272a" />
                            <XAxis type="number" stroke="#a1a1aa" fontSize={12} tickLine={false} />
                            <YAxis dataKey="feature" type="category" stroke="#a1a1aa" fontSize={11} width={120} tickLine={false} />
                            <Tooltip
                                cursor={{ fill: '#27272a' }}
                                contentStyle={{ backgroundColor: '#18181b', border: '1px solid #27272a', borderRadius: '8px' }}
                                itemStyle={{ color: '#fff' }}
                                formatter={(value: number) => [value.toFixed(4), "Importance Score"]}
                            />
                            <Bar dataKey="importance" fill="#10b981" radius={[0, 4, 4, 0]} animationDuration={1000} />
                        </BarChart>
                    </ResponsiveContainer>
                </div>
            </div>

            <div className="bg-zinc-900 border border-zinc-800 p-5 rounded-xl flex gap-3 text-sm text-zinc-400">
                <BookOpen className="shrink-0 text-zinc-500" size={20} />
                <p><strong>Note on feature importance:</strong> Feature importance indicates how useful a particular variable was for the model's decision-making process (e.g., maximizing node purity in an ensemble tree or varying heavily in SHAP/Permutation tests). It does <em>not</em> establish direct causality for real-world stock market mechanics.</p>
            </div>
        </div>
    );
}
