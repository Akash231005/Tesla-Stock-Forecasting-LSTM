import { useEffect, useState } from "react";
import { getFinalModel } from "../services/api";
import { Cpu, CheckCircle2, ShieldCheck, Database, Zap } from "lucide-react";
import KpiCard from "../components/KpiCard";

export default function FinalModel() {
    const [data, setData] = useState<any>(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        async function load() {
            try {
                const model = await getFinalModel();
                setData(model);
            } catch (err) {
                console.error(err);
            } finally {
                setLoading(false);
            }
        }
        load();
    }, []);

    if (loading) return <div className="p-8 text-center text-muted animate-pulse">Retrieving final model details...</div>;
    if (!data) return <div className="p-8 text-center text-muted">No model data available</div>;

    return (
        <div className="space-y-6 fade-in max-w-5xl">
            <div>
                <h1 className="text-2xl font-bold">Selected Model Configuration</h1>
                <p className="text-muted text-sm mt-1">Detailed view of the Deep Learning sequence model used for production inference.</p>
            </div>

            <div className="bg-surface border border-border rounded-xl p-6 relative overflow-hidden">
                <div className="absolute top-0 right-0 p-8 opacity-5">
                    <Cpu size={256} />
                </div>

                <div className="relative z-10 space-y-8">
                    <div className="flex items-center gap-4">
                        <div className="w-16 h-16 rounded-full bg-primary/20 flex items-center justify-center text-primary">
                            <CheckCircle2 size={32} />
                        </div>
                        <div>
                            <h2 className="text-3xl font-black">{data.name}</h2>
                            <div className="flex items-center gap-2 mt-1 text-zinc-400">
                                <ShieldCheck size={16} className="text-primary" /> Validated across 5 walk-forward segments
                            </div>
                        </div>
                    </div>

                    <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                        <KpiCard title="Evaluated Features" value={data.feature_count} icon={<Database size={16} />} />
                        <KpiCard title="Lookback Window" value={`${data.lookback_window} Days`} icon={<Zap size={16} />} />
                        <KpiCard title="Optimizer" value={data.optimizer} />
                        <KpiCard title="Loss Function" value={data.loss} />
                    </div>

                    <div>
                        <h3 className="text-sm font-bold uppercase tracking-wide text-zinc-500 mb-3">Target Objective: Validation vs Test</h3>
                        <div className="flex gap-4">
                            <div className="flex-1 bg-zinc-900 border border-zinc-800 p-4 rounded-lg">
                                <div className="text-xs text-zinc-400 mb-1">Hold-out Validation RMSE</div>
                                <div className="text-xl font-bold font-mono text-white">{data.validation_metrics.RMSE?.toFixed(4) || "N/A"}</div>
                            </div>
                            <div className="flex-1 bg-zinc-900 border border-zinc-800 p-4 rounded-lg">
                                <div className="text-xs text-zinc-400 mb-1">Final Test RMSE</div>
                                <div className="text-xl font-bold font-mono text-primary">{data.test_metrics.RMSE?.toFixed(4)}</div>
                            </div>
                        </div>
                    </div>

                    <div>
                        <h3 className="text-sm font-bold uppercase tracking-wide text-zinc-500 mb-3">Model Architecture Pipeline</h3>
                        <div className="bg-zinc-950 border border-zinc-800 rounded-lg p-5 font-mono text-sm overflow-x-auto text-zinc-300">
                            <div className="flex items-center whitespace-nowrap">
                                {data.architecture.split("->").map((layer: string, i: number, arr: any[]) => (
                                    <div key={i} className="flex items-center">
                                        <div className="px-4 py-2 border border-blue-500/30 bg-blue-500/10 rounded text-blue-300 font-bold shadow-sm">
                                            {layer.trim()}
                                        </div>
                                        {i < arr.length - 1 && <div className="w-8 h-px bg-zinc-700 mx-2 relative"><div className="absolute right-0 top-1/2 -translate-y-1/2 border-y-4 border-y-transparent border-l-4 border-l-zinc-700"></div></div>}
                                    </div>
                                ))}
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
}
