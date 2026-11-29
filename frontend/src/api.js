
import axios from 'axios'

const API = axios.create({
  baseURL: 'https://land-acquisition-risk-intelligence-india.onrender.com/api',
})

export const getDashboard = () => API.get('/dashboard')
export const getMetrics = () => API.get('/metrics')
export const getStates = () => API.get('/states')
export const getFeatureImportance = () => API.get('/feature-importance')
export const predictRisk = (data) => API.post('/predict', data)

export default API

