on run
	set appPath to POSIX path of (path to me)
	set launcherPath to appPath & "Contents/Resources/launch.sh"
	try
		do shell script "/bin/bash " & quoted form of launcherPath
	on error errorMessage
		display alert "QA Desk could not open" message errorMessage as critical
	end try
end run
