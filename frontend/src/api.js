import axios from 'axios'

const API = axios.create({
  baseURL: 'http://127.0.0.1:5000/api',
})

export const getDashboard = () => API.get('/dashboard')
export const getMetrics = () => API.get('/metrics')
export const getStates = () => API.get('/states')
export const getFeatureImportance = () => API.get('/feature-importance')
export const predictRisk = (data) => API.post('/predict', data)

export default API
