## Version 2.0.0

This version is a breaking change! This is a whole clean up, improved and generally given more love than it originally had. This includes a massive quantity of database and model changes that are not supported with older, non-python versions.

Unfortunately, there is no support to migrate to the newer 2.0.0, this will mean an entirely new start per user for any users having older versions of Scout.

## What's new
 - Models are no longer bundled in with the app. On first install it will download the default model Clip ViT-B16 if it isn't already installed. This is applicable for other model as well.
 - Added update functionality, Scout can check for updates and prompt to update. This is optional and can be ignored to avoid moving onto later updates.
 - Added an "about" section to settings that includes the local app version.
 - Models are now managed in a new modal accessed under `settings` -> `models` which allows for a clearer understanding of the model's sizes, what they're good for and control which ones to download and delete any previously downloaded ones.

## Under the Hood
 - Removed `MobileCLIP` as an available model as the licence couldn't be supported for Scout.
 - Redesigned many of the modals and other components to be cleaner and look nicer.
 - The database and models are included in "%APPDATA%\com.jamster.scout" which allows the "delete application data" option in the uninstaller wizard to actually find and uninstall the data.