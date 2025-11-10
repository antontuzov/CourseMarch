import React from 'react';
import { courseStructure } from '../data/courseData';
import CourseLayout from './CourseLayout';

const LandingPage: React.FC = () => {
  return (
    <CourseLayout>
      <div className="bg-white rounded-lg shadow-md p-6">
        <div className="text-center mb-10">
          <h1 className="text-3xl md:text-4xl font-bold text-gray-900 mb-4">
            {courseStructure.title}
          </h1>
          <p className="text-xl text-gray-600 mb-6">
            Master artificial intelligence and machine learning from mathematical foundations to production deployment
          </p>
          <div className="flex flex-wrap justify-center gap-4 mb-8">
            <span className="bg-blue-100 text-blue-800 px-4 py-2 rounded-full font-medium">
              {courseStructure.duration}
            </span>
            <span className="bg-emerald-100 text-emerald-800 px-4 py-2 rounded-full font-medium">
              Hands-on Projects
            </span>
            <span className="bg-violet-100 text-violet-800 px-4 py-2 rounded-full font-medium">
              Dual Language (JS/Python)
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-8 mb-10">
          <div className="bg-gradient-to-br from-blue-50 to-indigo-50 p-6 rounded-lg border border-blue-100">
            <h2 className="text-2xl font-bold text-gray-800 mb-4">What You'll Learn</h2>
            <ul className="space-y-3">
              <li className="flex items-start">
                <span className="text-blue-500 mr-2">✓</span>
                <span>Mathematical foundations: Linear algebra, calculus, probability</span>
              </li>
              <li className="flex items-start">
                <span className="text-blue-500 mr-2">✓</span>
                <span>Machine learning algorithms: Regression, classification, clustering</span>
              </li>
              <li className="flex items-start">
                <span className="text-blue-500 mr-2">✓</span>
                <span>Deep learning: Neural networks, CNNs, RNNs, Transformers</span>
              </li>
              <li className="flex items-start">
                <span className="text-blue-500 mr-2">✓</span>
                <span>Production deployment: APIs, containers, cloud platforms</span>
              </li>
            </ul>
          </div>

          <div className="bg-gradient-to-br from-amber-50 to-orange-50 p-6 rounded-lg border border-amber-100">
            <h2 className="text-2xl font-bold text-gray-800 mb-4">Prerequisites</h2>
            <ul className="space-y-3">
              {courseStructure.prerequisites.map((prereq, index) => (
                <li key={index} className="flex items-start">
                  <span className="text-amber-500 mr-2">•</span>
                  <span>{prereq}</span>
                </li>
              ))}
            </ul>
            <div className="mt-6 p-4 bg-white rounded-lg border border-amber-200">
              <h3 className="font-semibold text-amber-800 mb-2">Recommended Preparation</h3>
              <p className="text-sm text-gray-600">
                If you're new to programming, we recommend completing an introductory JavaScript or Python course first.
              </p>
            </div>
          </div>
        </div>

        <div className="mb-10">
          <h2 className="text-2xl font-bold text-gray-800 mb-6 text-center">Course Modules</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            {courseStructure.modules.map((module, index) => (
              <div 
                key={module.id} 
                className="border border-gray-200 rounded-lg p-5 hover:shadow-md transition-all duration-300 hover:-translate-y-1"
              >
                <div className="flex items-center mb-3">
                  <div className={`w-10 h-10 rounded-full bg-${module.color}-500 flex items-center justify-center text-white font-bold mr-3`}>
                    {index + 1}
                  </div>
                  <h3 className="font-bold text-gray-800">{module.title}</h3>
                </div>
                <p className="text-sm text-gray-600 mb-3">{module.duration}</p>
                <ul className="text-sm text-gray-500 space-y-1">
                  {module.weeks.slice(0, 2).map((week, weekIndex) => (
                    <li key={weekIndex} className="flex items-start">
                      <span className="mr-2">•</span>
                      <span>Week {week.week}: {week.title}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </div>

        <div className="text-center">
          <button className="bg-gradient-to-r from-blue-600 to-indigo-700 text-white font-bold py-3 px-8 rounded-lg hover:from-blue-700 hover:to-indigo-800 transition-all duration-300 transform hover:scale-105">
            Start Learning Today
          </button>
          <p className="mt-4 text-gray-500 text-sm">
            Join thousands of students mastering AI/ML with our interactive platform
          </p>
        </div>
      </div>
    </CourseLayout>
  );
};

export default LandingPage;