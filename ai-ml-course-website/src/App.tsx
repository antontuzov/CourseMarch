import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Dashboard from './components/Dashboard/Dashboard'
import MLModule from './components/LearningModule/MLModule';
import ProjectTracker from './components/Projects/ProjectTracker';
import UserProfile from './components/User/UserProfile';

function App() {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/week/:weekNumber" element={<MLModule />} />
        <Route path="/projects" element={<ProjectTracker />} />
        <Route path="/profile" element={<UserProfile />} />
      </Routes>
    </Router>
  )
}

export default App