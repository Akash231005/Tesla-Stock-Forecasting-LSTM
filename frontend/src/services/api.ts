import axios from 'axios';

const api = axios.create({
    baseURL: 'http://localhost:8000/api',
});

export const getOverview = async () => (await api.get('/overview')).data;
export const getHistoricalData = async (period = '1y') => (await api.get(`/historical?period=${period}`)).data;
export const getModels = async () => (await api.get('/models')).data;
export const getModelComparison = async () => (await api.get('/model-comparison')).data;
export const getFinalModel = async () => (await api.get('/final-model')).data;
export const getExplainability = async () => (await api.get('/explainability')).data;
export const getWalkForward = async () => (await api.get('/walk-forward')).data;
export const getErrors = async () => (await api.get('/errors')).data;
export const predict = async (horizon = 'next_trading_day') => (await api.post('/predict', { horizon })).data;
