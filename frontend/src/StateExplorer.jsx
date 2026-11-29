
import { useEffect, useMemo, useState } from 'react'
import { getStates } from './api'
import { Search, Map, LoaderCircle, ArrowUpDown } from 'lucide-react'

function StateExplorer() {
  const [data, setData] = useState([])
  const [loading, setLoading] = useState(true)
  const [search, setSearch] = useState('')
  const [sortBy, setSortBy] = useState('total_projects')

  useEffect(() => {
    getStates()
      .then((res) => setData(res.data.state_analytics))
      .catch((err) => console.error(err))
      .finally(() => setLoading(false))
  }, [])

  const filteredData = useMemo(() => {
    return data
      .filter((item) =>
        item.state.toLowerCase().includes(search.toLowerCase())
      )
      .sort((a, b) => b[sortBy] - a[sortBy])
  }, [data, search, sortBy])

  if (loading) {
    return (
      <div className="flex justify-center p-20">
        <LoaderCircle className="animate-spin text-blue-600" size={32} />
      </div>
    )
  }

  return (
    <div>
      <div className="mb-8">
        <h1 className="text-2xl font-bold">State Explorer</h1>
        <p className="text-slate-500 text-sm mt-1">
          Explore simulated land acquisition statistics across states and UTs.
        </p>
      </div>

      <div className="bg-white border border-slate-200 rounded-2xl p-5 mb-6">
        <div className="flex flex-col md:flex-row justify-between gap-4">
          <div className="relative w-full md:max-w-md">
            <Search className="absolute left-3 top-3 text-slate-400" size={18} />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search state or UT..."
              className="w-full border border-slate-200 rounded-xl py-2.5 pl-10 pr-4 outline-none focus:ring-2 focus:ring-blue-100 focus:border-blue-400"
            />
          </div>

          <div className="flex items-center gap-2">
            <ArrowUpDown size={18} className="text-slate-400" />
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value)}
              className="border border-slate-200 rounded-xl p-2.5 outline-none bg-white text-sm"
            >
              <option value="total_projects">Sort by Projects</option>
              <option value="average_delay_days">Sort by Average Delay</option>
              <option value="high_risk_count">Sort by High Risk</option>
            </select>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-5 mb-6">
        <SummaryCard title="Regions Listed" value={data.length} />
        <SummaryCard
          title="Projects Displayed"
          value={filteredData.reduce((sum, item) => sum + item.total_projects, 0).toLocaleString('en-IN')}
        />
        <SummaryCard
          title="High Risk Projects"
          value={filteredData.reduce((sum, item) => sum + item.high_risk_count, 0).toLocaleString('en-IN')}
        />
      </div>

      <div className="bg-white border border-slate-200 rounded-2xl overflow-hidden">
        <div className="p-5 border-b border-slate-200 flex items-center gap-3">
          <Map className="text-blue-600" size={22} />
          <div>
            <h2 className="font-semibold">Regional Statistics</h2>
            <p className="text-xs text-slate-400 mt-1">
              {filteredData.length} regions found
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-50 text-slate-500">
              <tr>
                <th className="px-5 py-4 font-medium">State / UT</th>
                <th className="px-5 py-4 font-medium">Projects</th>
                <th className="px-5 py-4 font-medium">Avg Delay</th>
                <th className="px-5 py-4 font-medium">Low Risk</th>
                <th className="px-5 py-4 font-medium">Medium Risk</th>
                <th className="px-5 py-4 font-medium">High Risk</th>
              </tr>
            </thead>

            <tbody className="divide-y divide-slate-100">
              {filteredData.map((item) => (
                <tr key={item.state} className="hover:bg-slate-50 transition">
                  <td className="px-5 py-4 font-medium text-slate-700 whitespace-nowrap">
                    {item.state}
                  </td>
                  <td className="px-5 py-4">{item.total_projects.toLocaleString('en-IN')}</td>
                  <td className="px-5 py-4">{item.average_delay_days} days</td>
                  <td className="px-5 py-4 text-green-600">{item.low_risk_count}</td>
                  <td className="px-5 py-4 text-amber-600">{item.medium_risk_count}</td>
                  <td className="px-5 py-4 text-red-600">{item.high_risk_count}</td>
                </tr>
              ))}

              {filteredData.length === 0 && (
                <tr>
                  <td colSpan="6" className="text-center p-10 text-slate-400">
                    No state found
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="mt-6 text-xs text-slate-400">
        Statistics are generated from synthetic project data and do not represent actual state-level government records.
      </div>
    </div>
  )
}

function SummaryCard({ title, value }) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5">
      <p className="text-sm text-slate-500">{title}</p>
      <h3 className="text-2xl font-bold mt-2">{value}</h3>
    </div>
  )
}

export default StateExplorer
