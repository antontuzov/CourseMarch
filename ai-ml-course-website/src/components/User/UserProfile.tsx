import React, { useState } from 'react';
import useProgressTracking from '../../hooks/useProgressTracking';

interface UserProfileData {
  name: string;
  email: string;
  learningGoal: string;
  experienceLevel: string;
  preferredLanguage: string;
}

const UserProfile: React.FC = () => {
  const { progress } = useProgressTracking();
  
  // Get user profile from localStorage or set default values
  const savedProfile = localStorage.getItem('userProfile');
  const initialProfile: UserProfileData = savedProfile 
    ? JSON.parse(savedProfile) 
    : {
        name: '',
        email: '',
        learningGoal: 'career_change',
        experienceLevel: 'beginner',
        preferredLanguage: 'both'
      };
  
  const [profile, setProfile] = useState<UserProfileData>(initialProfile);
  const [isEditing, setIsEditing] = useState(!savedProfile);

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, value } = e.target;
    setProfile(prev => ({
      ...prev,
      [name]: value
    }));
  };

  const handleSave = () => {
    localStorage.setItem('userProfile', JSON.stringify(profile));
    setIsEditing(false);
  };

  const handleEdit = () => {
    setIsEditing(true);
  };

  // Calculate statistics
  const totalWeeks = 12;
  const completedWeeks = progress.completedLessons.length;
  const progressPercentage = Math.round((completedWeeks / totalWeeks) * 100);
  
  const totalExercises = 24; // 2 exercises per week
  const completedExercises = progress.completedExercises.length;
  const exercisePercentage = Math.round((completedExercises / totalExercises) * 100);
  
  const totalTimeSpent = Object.values(progress.timeSpent).reduce((acc, time) => acc + time, 0);
  
  const completedProjects = Object.values(progress.projectStatus).filter(status => status === 'completed').length;

  return (
    <div className="bg-white rounded-lg shadow-md p-6">
      <div className="flex justify-between items-center mb-6">
        <h2 className="text-2xl font-bold text-gray-800">User Profile</h2>
        {isEditing ? (
          <button
            onClick={handleSave}
            className="bg-blue-600 text-white px-4 py-2 rounded-lg hover:bg-blue-700 transition-colors duration-200"
          >
            Save Profile
          </button>
        ) : (
          <button
            onClick={handleEdit}
            className="bg-gray-200 text-gray-800 px-4 py-2 rounded-lg hover:bg-gray-300 transition-colors duration-200"
          >
            Edit Profile
          </button>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8">
        <div className="bg-blue-50 p-4 rounded-lg border border-blue-100">
          <h3 className="font-semibold text-blue-800">Course Progress</h3>
          <p className="text-2xl font-bold text-blue-600">{progressPercentage}%</p>
          <p className="text-sm text-blue-700">{completedWeeks} of {totalWeeks} weeks completed</p>
        </div>
        
        <div className="bg-emerald-50 p-4 rounded-lg border border-emerald-100">
          <h3 className="font-semibold text-emerald-800">Exercises</h3>
          <p className="text-2xl font-bold text-emerald-600">{exercisePercentage}%</p>
          <p className="text-sm text-emerald-700">{completedExercises} of {totalExercises} completed</p>
        </div>
        
        <div className="bg-amber-50 p-4 rounded-lg border border-amber-100">
          <h3 className="font-semibold text-amber-800">Projects</h3>
          <p className="text-2xl font-bold text-amber-600">{completedProjects}/4</p>
          <p className="text-sm text-amber-700">Capstone projects completed</p>
        </div>
      </div>

      <div className="mb-8">
        <h3 className="text-lg font-bold text-gray-800 mb-4">Learning Statistics</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="border border-gray-200 rounded-lg p-4">
            <h4 className="font-semibold text-gray-700 mb-2">Time Spent Learning</h4>
            <p className="text-2xl font-bold text-gray-800">
              {Math.floor(totalTimeSpent / 60)}h {totalTimeSpent % 60}m
            </p>
          </div>
          
          <div className="border border-gray-200 rounded-lg p-4">
            <h4 className="font-semibold text-gray-700 mb-2">Average Time per Week</h4>
            <p className="text-2xl font-bold text-gray-800">
              {completedWeeks > 0 ? Math.floor(totalTimeSpent / completedWeeks) : 0}m
            </p>
          </div>
        </div>
      </div>

      <div className="border-t border-gray-200 pt-6">
        <h3 className="text-lg font-bold text-gray-800 mb-4">Profile Information</h3>
        
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Full Name</label>
            {isEditing ? (
              <input
                type="text"
                name="name"
                value={profile.name}
                onChange={handleInputChange}
                className="w-full border border-gray-300 rounded px-3 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500"
                placeholder="Enter your full name"
              />
            ) : (
              <p className="text-gray-800">{profile.name || 'Not set'}</p>
            )}
          </div>
          
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Email Address</label>
            {isEditing ? (
              <input
                type="email"
                name="email"
                value={profile.email}
                onChange={handleInputChange}
                className="w-full border border-gray-300 rounded px-3 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500"
                placeholder="Enter your email"
              />
            ) : (
              <p className="text-gray-800">{profile.email || 'Not set'}</p>
            )}
          </div>
          
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Learning Goal</label>
            {isEditing ? (
              <select
                name="learningGoal"
                value={profile.learningGoal}
                onChange={handleInputChange}
                className="w-full border border-gray-300 rounded px-3 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                <option value="career_change">Career Change</option>
                <option value="skill_enhancement">Skill Enhancement</option>
                <option value="academic">Academic</option>
                <option value="personal_interest">Personal Interest</option>
              </select>
            ) : (
              <p className="text-gray-800">
                {{
                  career_change: 'Career Change',
                  skill_enhancement: 'Skill Enhancement',
                  academic: 'Academic',
                  personal_interest: 'Personal Interest'
                }[profile.learningGoal] || 'Not set'}
              </p>
            )}
          </div>
          
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Experience Level</label>
            {isEditing ? (
              <select
                name="experienceLevel"
                value={profile.experienceLevel}
                onChange={handleInputChange}
                className="w-full border border-gray-300 rounded px-3 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                <option value="beginner">Beginner</option>
                <option value="intermediate">Intermediate</option>
                <option value="advanced">Advanced</option>
              </select>
            ) : (
              <p className="text-gray-800">
                {{
                  beginner: 'Beginner',
                  intermediate: 'Intermediate',
                  advanced: 'Advanced'
                }[profile.experienceLevel] || 'Not set'}
              </p>
            )}
          </div>
          
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Preferred Language</label>
            {isEditing ? (
              <select
                name="preferredLanguage"
                value={profile.preferredLanguage}
                onChange={handleInputChange}
                className="w-full border border-gray-300 rounded px-3 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                <option value="javascript">JavaScript</option>
                <option value="python">Python</option>
                <option value="both">Both</option>
              </select>
            ) : (
              <p className="text-gray-800">
                {{
                  javascript: 'JavaScript',
                  python: 'Python',
                  both: 'Both Languages'
                }[profile.preferredLanguage] || 'Not set'}
              </p>
            )}
          </div>
        </div>
      </div>

      <div className="mt-8 border-t border-gray-200 pt-6">
        <h3 className="text-lg font-bold text-gray-800 mb-4">Learning Preferences</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="bg-gray-50 p-4 rounded-lg">
            <h4 className="font-semibold text-gray-700 mb-2">Notifications</h4>
            <p className="text-sm text-gray-600">Email notifications are {profile.email ? 'enabled' : 'disabled'}</p>
          </div>
          
          <div className="bg-gray-50 p-4 rounded-lg">
            <h4 className="font-semibold text-gray-700 mb-2">Progress Tracking</h4>
            <p className="text-sm text-gray-600">Auto-saved every 30 seconds</p>
          </div>
          
          <div className="bg-gray-50 p-4 rounded-lg">
            <h4 className="font-semibold text-gray-700 mb-2">Data Privacy</h4>
            <p className="text-sm text-gray-600">Your progress is stored locally</p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default UserProfile;