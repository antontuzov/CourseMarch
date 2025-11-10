import React from 'react';
import { Link } from 'react-router-dom';
import { courseStructure } from '../../data/courseData';
import useProgressTracking from '../../hooks/useProgressTracking';

const ProjectTracker: React.FC = () => {
  const { updateProjectStatus, getProjectStatus } = useProgressTracking();

  const handleStatusChange = (projectId: string, status: 'not_started' | 'in_progress' | 'completed') => {
    updateProjectStatus(projectId, status);
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'completed': return 'bg-green-100 text-green-800';
      case 'in_progress': return 'bg-yellow-100 text-yellow-800';
      case 'not_started': return 'bg-gray-100 text-gray-800';
      default: return 'bg-gray-100 text-gray-800';
    }
  };

  const getStatusText = (status: string) => {
    switch (status) {
      case 'completed': return 'Completed';
      case 'in_progress': return 'In Progress';
      case 'not_started': return 'Not Started';
      default: return 'Not Started';
    }
  };

  return (
    <div className="bg-white rounded-lg shadow-md p-6">
      <h2 className="text-2xl font-bold text-gray-800 mb-6">Capstone Projects</h2>
      
      <div className="space-y-6">
        {courseStructure.capstoneProjects.map((project) => {
          const status = getProjectStatus(project.id);
          const weekData = courseStructure.modules
            .flatMap(module => module.weeks)
            .find(week => week.week === project.week);
          
          return (
            <div key={project.id} className="border border-gray-200 rounded-lg p-5 hover:shadow-md transition-shadow duration-300">
              <div className="flex justify-between items-start mb-3">
                <div>
                  <h3 className="text-xl font-bold text-gray-800">{project.title}</h3>
                  <p className="text-gray-600 mt-1">{project.description}</p>
                </div>
                <span className={`px-3 py-1 rounded-full text-sm font-medium ${getStatusColor(status)}`}>
                  {getStatusText(status)}
                </span>
              </div>
              
              <div className="mb-4">
                <p className="text-sm text-gray-600 mb-2">
                  Associated with: <Link to={`/week/${project.week}`} className="text-blue-600 hover:underline">
                    Week {project.week}: {weekData?.title || 'Advanced Topics'}
                  </Link>
                </p>
                
                <div className="flex flex-wrap gap-2 mt-3">
                  {project.technologies.map((tech, index) => (
                    <span key={index} className="bg-blue-100 text-blue-800 px-2 py-1 rounded text-xs">
                      {tech}
                    </span>
                  ))}
                </div>
              </div>
              
              <div className="flex space-x-3">
                <select
                  value={status}
                  onChange={(e) => handleStatusChange(project.id, e.target.value as any)}
                  className="border border-gray-300 rounded px-3 py-1 text-sm"
                >
                  <option value="not_started">Not Started</option>
                  <option value="in_progress">In Progress</option>
                  <option value="completed">Completed</option>
                </select>
                
                <Link 
                  to={`/week/${project.week}`} 
                  className="bg-blue-600 text-white px-4 py-1 rounded text-sm hover:bg-blue-700 transition-colors duration-200"
                >
                  View Week {project.week}
                </Link>
              </div>
            </div>
          );
        })}
      </div>
      
      <div className="mt-8 p-4 bg-blue-50 rounded-lg border border-blue-100">
        <h3 className="font-bold text-blue-800 mb-2">Project Submission Guidelines</h3>
        <p className="text-blue-700 text-sm">
          Complete each capstone project by the end of its associated week. 
          Upload your code to the course platform and submit for review. 
          Projects are a key part of your final grade.
        </p>
      </div>
    </div>
  );
};

export default ProjectTracker;