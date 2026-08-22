import { GitBranch, BrainCircuit, Cpu } from "lucide-react";

export default function LstmVsGru() {
    return (
        <div className="space-y-6 fade-in max-w-5xl">
            <div>
                <h1 className="text-2xl font-bold">Deep Learning: LSTM vs GRU</h1>
                <p className="text-muted text-sm mt-1">Comparing the two recurrent neural network architectures evaluated for sequence modeling.</p>
            </div>

            <div className="bg-blue-500/5 border border-blue-500/20 p-5 rounded-xl text-sm text-blue-200">
                <h3 className="font-bold flex items-center gap-2 mb-2 text-blue-400"><BrainCircuit size={18} /> Why Compare Them?</h3>
                Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) networks are both designed to handle vanishing gradients in traditional RNNs. While LSTMs use three distinct gates (input, output, forget) and a separate cell state, GRUs are more streamlined with only two gates (update, reset) and no separate cell state. We trained both to determine if the extra complexity of LSTM yields better TSLA forecasting accuracy.
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {/* LSTM Card */}
                <div className="bg-surface border border-border p-6 rounded-xl flex flex-col">
                    <h2 className="text-xl font-bold flex items-center gap-2 mb-4">
                        <span className="w-8 h-8 rounded bg-primary/20 flex items-center justify-center text-primary"><GitBranch size={16} /></span>
                        Enhanced LSTM
                    </h2>

                    <div className="flex-1 space-y-6">
                        <div>
                            <h4 className="text-xs uppercase text-zinc-500 font-bold tracking-wider mb-2">Architecture Block</h4>
                            <div className="bg-zinc-900 border border-zinc-800 p-4 rounded-lg font-mono text-sm text-zinc-300">
                                Input(60, 26) <br />
                                ↓<br />
                                <span className="text-primary font-bold">LSTM (64 units, return seq)</span> <br />
                                Dropout (0.2) <br />
                                ↓<br />
                                <span className="text-primary font-bold">LSTM (32 units)</span> <br />
                                ↓<br />
                                Dense (16, relu) <br />
                                ↓<br />
                                Dense (1)
                            </div>
                        </div>

                        <div className="grid grid-cols-2 gap-3">
                            <div className="p-3 bg-zinc-900/50 rounded border border-zinc-800">
                                <div className="text-xs text-zinc-500">Parameters</div>
                                <div className="font-mono text-lg text-white">~33K</div>
                            </div>
                            <div className="p-3 bg-zinc-900/50 rounded border border-zinc-800">
                                <div className="text-xs text-zinc-500">Training Speed</div>
                                <div className="font-mono text-lg text-white">Baseline</div>
                            </div>
                        </div>

                        <ul className="text-sm text-zinc-400 list-disc pl-4 space-y-2">
                            <li>Excellent at capturing very long dependencies.</li>
                            <li>Slightly more prone to overfitting than GRU on smaller datasets.</li>
                            <li>Emerged as the <strong>Final Selection</strong> due to superior generalization on the validation set.</li>
                        </ul>
                    </div>
                </div>

                {/* GRU Card */}
                <div className="bg-surface border border-border p-6 rounded-xl flex flex-col">
                    <h2 className="text-xl font-bold flex items-center gap-2 mb-4">
                        <span className="w-8 h-8 rounded bg-[#a855f7]/20 flex items-center justify-center text-[#a855f7]"><Cpu size={16} /></span>
                        Gated Recurrent Unit
                    </h2>

                    <div className="flex-1 space-y-6">
                        <div>
                            <h4 className="text-xs uppercase text-zinc-500 font-bold tracking-wider mb-2">Architecture Block</h4>
                            <div className="bg-zinc-900 border border-zinc-800 p-4 rounded-lg font-mono text-sm text-zinc-300">
                                Input(60, 26) <br />
                                ↓<br />
                                <span className="text-[#a855f7] font-bold">GRU (64 units, return seq)</span> <br />
                                Dropout (0.2) <br />
                                ↓<br />
                                <span className="text-[#a855f7] font-bold">GRU (32 units)</span> <br />
                                ↓<br />
                                Dense (16, relu) <br />
                                ↓<br />
                                Dense (1)
                            </div>
                        </div>

                        <div className="grid grid-cols-2 gap-3">
                            <div className="p-3 bg-zinc-900/50 rounded border border-zinc-800">
                                <div className="text-xs text-zinc-500">Parameters</div>
                                <div className="font-mono text-lg text-white">~25K</div>
                            </div>
                            <div className="p-3 bg-zinc-900/50 rounded border border-zinc-800">
                                <div className="text-xs text-zinc-500">Training Speed</div>
                                <div className="font-mono text-lg text-white">~15% Faster</div>
                            </div>
                        </div>

                        <ul className="text-sm text-zinc-400 list-disc pl-4 space-y-2">
                            <li>Lighter weight and faster to converge.</li>
                            <li>Performed competitively against LSTM on the test set.</li>
                            <li>Generated slightly more aggressive volatility reactions than LSTM in raw outputs.</li>
                        </ul>
                    </div>
                </div>
            </div>
        </div>
    );
}
