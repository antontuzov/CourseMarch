import React from 'react';
import { Link } from 'react-router-dom';
import CourseLayout from '../CourseLayout';
import { courseStructure } from '../../data/courseData';
import { CourseModule } from '../../types/course';
import useProgressTracking from '../../hooks/useProgressTracking';

const Dashboard: React.FC = () => {
  const { progress } = useProgressTracking();
  
  // Calculate overall progress
  const totalWeeks = courseStructure.modules.reduce((acc, module) => acc + module.weeks.length, 0);
  const completedWeeks = progress.completedLessons.length;
  const progressPercentage = Math.round((completedWeeks / totalWeeks) * 100);
  
  // Calculate exercise progress
  const totalExercises = courseStructure.modules.reduce((acc, module) => 
    acc + module.weeks.length * 2, 0); // 2 exercises per week
  const completedExercises = progress.completedExercises.length;
  const exercisePercentage = Math.round((completedExercises / totalExercises) * 100);
  
  // Find current week
  const currentWeek = Math.min(completedWeeks + 1, totalWeeks);
  
  // Calculate time spent
  const totalTimeSpent = Object.values(progress.timeSpent).reduce((acc, time) => acc + time, 0);
  
  // Get module progress
  const getModuleProgress = (module: CourseModule) => {
    const moduleWeeks = module.weeks.length;
    const completedModuleWeeks = module.weeks.filter(week => 
      progress.completedLessons.includes(week.week)
    ).length;
    return {
      total: moduleWeeks,
      completed: completedModuleWeeks,
      percentage: Math.round((completedModuleWeeks / moduleWeeks) * 100)
    };
  };

  return (
    <CourseLayout>
      <div className="bg-white rounded-lg shadow-md p-6">
        <h1 className="text-2xl font-bold text-gray-800 mb-6">Course Dashboard</h1>
        
        {/* Progress Summary */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-6 mb-8">
          <div className="bg-blue-50 p-4 rounded-lg border border-blue-100">
            <h3 className="font-semibold text-blue-800">Course Progress</h3>
            <p className="text-2xl font-bold text-blue-600">{progressPercentage}%</p>
            <p className="text-sm text-blue-700">{completedWeeks} of {totalWeeks} weeks completed</p>
            <div className="mt-2 w-full bg-blue-200 rounded-full h-2">
              <div 
                className="bg-blue-600 h-2 rounded-full" 
                style={{ width: `${progressPercentage}%` }}
              ></div>
            </div>
          </div>
          
          <div className="bg-emerald-50 p-4 rounded-lg border border-emerald-100">
            <h3 className="font-semibold text-emerald-800">Exercise Progress</h3>
            <p className="text-2xl font-bold text-emerald-600">{exercisePercentage}%</p>
            <p className="text-sm text-emerald-700">{completedExercises} of {totalExercises} exercises completed</p>
            <div className="mt-2 w-full bg-emerald-200 rounded-full h-2">
              <div 
                className="bg-emerald-600 h-2 rounded-full" 
                style={{ width: `${exercisePercentage}%` }}
              ></div>
            </div>
          </div>
          
          <div className="bg-violet-50 p-4 rounded-lg border border-violet-100">
            <h3 className="font-semibold text-violet-800">Current Week</h3>
            <p className="text-2xl font-bold text-violet-600">Week {currentWeek}</p>
            <p className="text-sm text-violet-700">{courseStructure.modules.flatMap(m => m.weeks).find(w => w.week === currentWeek)?.title || 'Advanced Topics'}</p>
          </div>
          
          <div className="bg-amber-50 p-4 rounded-lg border border-amber-100">
            <h3 className="font-semibold text-amber-800">Time Spent</h3>
            <p className="text-2xl font-bold text-amber-600">{Math.round(totalTimeSpent / 60)}h {totalTimeSpent % 60}m</p>
            <p className="text-sm text-amber-700">Learning time</p>
          </div>
        </div>
        
        {/* Modules Progress */}
        <div className="mb-8">
          <h2 className="text-xl font-bold text-gray-800 mb-4">Module Progress</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {courseStructure.modules.map((module: CourseModule) => {
              const moduleProgress = getModuleProgress(module);
              return (
                <div key={module.id} className="border border-gray-200 rounded-lg p-4">
                  <div className="flex justify-between items-start mb-2">
                    <h3 className="font-semibold text-gray-800 text-sm">{module.title}</h3>
                    <span className="text-xs bg-gray-100 px-2 py-1 rounded">{moduleProgress.percentage}%</span>
                  </div>
                  <div className="w-full bg-gray-200 rounded-full h-2">
                    <div 
                      className={`h-2 rounded-full bg-${module.color}-500`} 
                      style={{ width: `${moduleProgress.percentage}%` }}
                    ></div>
                  </div>
                  <p className="text-xs text-gray-600 mt-2">{moduleProgress.completed} of {moduleProgress.total} weeks completed</p>
                </div>
              );
            })}
          </div>
        </div>
        
        {/* Modules Overview */}
        <div>
          <h2 className="text-xl font-bold text-gray-800 mb-4">Course Modules</h2>
          <div className="space-y-6">
            {courseStructure.modules.map((module: CourseModule) => (
              <div 
                key={module.id} 
                id={module.id}
                className="border border-gray-200 rounded-lg p-5 hover:shadow-md transition-shadow duration-300"
              >
                <div className="flex items-center justify-between mb-3">
                  <h3 className="text-lg font-bold text-gray-800">{module.title}</h3>
                  <span className="text-sm bg-gray-100 px-2 py-1 rounded">{module.duration}</span>
                </div>
                
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  {module.weeks.map((week) => (
                    <Link 
                      to={`/week/${week.week}`} 
                      key={week.week} 
                      className={`border border-gray-100 rounded p-4 hover:bg-gray-50 transition-colors duration-200 block ${
                        progress.completedLessons.includes(week.week) ? 'border-green-500 border-2' : ''
                      }`}
                    >
                      <div className="flex justify-between items-start">
                        <h4 className="font-semibold text-gray-800">Week {week.week}: {week.title}</h4>
                        {progress.completedLessons.includes(week.week) && (
                          <span className="text-green-500">✓</span>
                        )}
                      </div>
                      <ul className="mt-2 text-sm text-gray-600 space-y-1">
                        {week.topics.slice(0, 3).map((topic, index) => (
                          <li key={index} className="flex items-start">
                            <span className="text-blue-500 mr-2">•</span>
                            <span>{topic}</span>
                          </li>
                        ))}
                      </ul>
                      <div className="mt-3 flex flex-wrap gap-1">
                        <span className="text-xs bg-blue-100 text-blue-800 px-2 py-1 rounded">JS</span>
                        <span className="text-xs bg-amber-100 text-amber-800 px-2 py-1 rounded">Python</span>
                      </div>
                    </Link>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </CourseLayout>
  );
};

export default Dashboard;