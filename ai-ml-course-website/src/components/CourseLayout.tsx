import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { courseStructure } from '../data/courseData';
import { CourseModule } from '../types/course';

interface CourseLayoutProps {
  children: React.ReactNode;
}

const CourseLayout: React.FC<CourseLayoutProps> = ({ children }) => {
  const location = useLocation();
  const isDashboard = location.pathname === '/';
  const isProjects = location.pathname === '/projects';
  const isProfile = location.pathname === '/profile';

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-gradient-to-r from-blue-600 to-indigo-700 text-white shadow-lg">
        <div className="container mx-auto px-4 py-6">
          <div className="flex justify-between items-center">
            <div>
              <h1 className="text-3xl font-bold">{courseStructure.title}</h1>
              <p className="text-blue-100 mt-2">{courseStructure.duration}</p>
            </div>
            <div className="flex space-x-3">
              {!isDashboard && (
                <Link 
                  to="/" 
                  className="bg-white text-blue-600 px-4 py-2 rounded-lg font-medium hover:bg-blue-50 transition-colors duration-200"
                >
                  Dashboard
                </Link>
              )}
              {!isProjects && (
                <Link 
                  to="/projects" 
                  className="bg-white text-blue-600 px-4 py-2 rounded-lg font-medium hover:bg-blue-50 transition-colors duration-200"
                >
                  Projects
                </Link>
              )}
              {!isProfile && (
                <Link 
                  to="/profile" 
                  className="bg-white text-blue-600 px-4 py-2 rounded-lg font-medium hover:bg-blue-50 transition-colors duration-200"
                >
                  Profile
                </Link>
              )}
            </div>
          </div>
          <div className="mt-4 flex flex-wrap gap-2">
            {courseStructure.prerequisites.map((prereq, index) => (
              <span key={index} className="bg-blue-500 bg-opacity-50 px-3 py-1 rounded-full text-sm">
                {prereq}
              </span>
            ))}
          </div>
        </div>
      </header>

      <div className="container mx-auto px-4 py-8 flex flex-col lg:flex-row">
        {/* Sidebar - Course Modules */}
        <aside className="w-full lg:w-1/4 mb-8 lg:mb-0 lg:pr-6">
          <div className="bg-white rounded-lg shadow-md p-6 sticky top-6">
            <h2 className="text-xl font-bold mb-4 text-gray-800">Course Modules</h2>
            <nav>
              <ul className="space-y-3">
                {courseStructure.modules.map((module: CourseModule) => (
                  <li key={module.id}>
                    <a 
                      href={`#${module.id}`} 
                      className="block p-3 rounded-lg hover:bg-gray-100 transition-colors duration-200"
                    >
                      <div className="flex items-center">
                        <div className={`w-3 h-3 rounded-full bg-${module.color}-500 mr-3`}></div>
                        <div>
                          <h3 className="font-semibold text-gray-800">{module.title}</h3>
                          <p className="text-sm text-gray-600">{module.duration}</p>
                        </div>
                      </div>
                    </a>
                  </li>
                ))}
              </ul>
            </nav>
          </div>
        </aside>

        {/* Main Content */}
        <main className="w-full lg:w-3/4">
          {children}
        </main>
      </div>
    </div>
  );
};

export default CourseLayout;