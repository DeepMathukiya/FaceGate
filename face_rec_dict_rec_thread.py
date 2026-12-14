import cv2
import threading
from datetime import datetime
import os
import time
from function import FaceRecognition

class DictionaryThread:
    def __init__(self, SAVE_FRAMES=False,recognized_folder=None, unrecognized_folder=None,known_embeddings=None, known_names=None,similarity_threshold=0.4):
        self.data =  {}
        # self.retry_interval = retry_interval
        self.lock = threading.Lock()
        self.running = True
        self.SAVE_FRAMES = SAVE_FRAMES  # Assuming you want to save frames by default
        self.recognized_folder = recognized_folder
        self.unrecognized_folder = unrecognized_folder
        self.known_emeddings = known_embeddings if known_embeddings is not None else []
        self.known_names = known_names if known_names is not None else []
        self.reco = FaceRecognition(embedding_matrix=self.known_emeddings, known_names=self.known_names, similarity_threshold=similarity_threshold)
        self.thread = threading.Thread(target=self._reco, daemon=True)
        self.thread.start()
        
    def _update(self , track_id=None, frame=None,cframe= None,y = None , max_sim=0.0):
        with self.lock:
            if track_id not in self.data.keys():
                self.data[track_id] = {
                    'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S"),
                    'counter': 1,
                    'frame': frame.copy(),
                    'cframe':[cframe.copy()],
                    'time': time.time(),
                    'similarity': max_sim,
                    "y":[y],
                    'recog': False
                    }   
            else: 
                if self.data[track_id]['similarity']< max_sim:
                    self.data[track_id]['timestamp'] = datetime.now().strftime("%Y%m%d_%H%M%S")
                    self.data[track_id]['frame'] = frame.copy()
                    self.data[track_id]['similarity'] = max_sim   
                
                self.data[track_id]['time'] = time.time()  
                self.data[track_id]['counter'] += 1
                self.data[track_id]['cframe'].append(cframe.copy())
                self.data[track_id]['y'].append(y)
                # self.data.update(dictionary)
    # def _save(self):
    #     if self.SAVE_FRAMES:
    #         while self.running:
    #             if self.data:
    #                 with self.lock:
    #                     k = self.data.copy()  # Create a copy of the data to avoid issues while iterating
    #                     for id, item in k.items():
    #                         if  time.time() - item['time'] > 10:
    #                             dict_data = self.data.pop(id) 
    #                             self.save_img(id ,dict_data)
    #                             print(f"[INFO] Removed ID {id} from dictionary after 10 seconds of inactivity.")
    #             time.sleep(0.2)  # Sleep for a while before checking again 
    
    def _reco(self):
        while self.running:
            with self.lock:
                data = self.data.copy()  # Create a copy of the data to avoid issues while iterating
            for id, item in data.items():
                if time.time() - item['time'] > 10 :  
                    dict_data = self.data.pop(id)
                    yin = dict_data['y'][0]
                    yout = dict_data['y'][-1]
                    if yin > yout:
                        print(f"[INFO] ID {id} Person is outgoing, removing from dictionary.")
                        continue
                    dict_data['label'],frame  = self.reco.recognize_best_face_frame(frames=dict_data['cframe']) 
                    if frame is None:
                        print(f"[INFO] No Face found for ID {id}, skipping save.")
                        continue
                    dict_data['cframe'].append(frame.copy() if frame is not None else None)
                    self.save_img(id ,dict_data)
            time.sleep(0.2)            
                             
    def _csave(self , frames,id):
        for i , frame in enumerate(frames):
            file_name = f"{id}_{i}.jpg"
            file_path = os.path.join(self.unrecognized_folder, file_name)
            cv2.imwrite(file_path, frame)
            print(f"[INFO] Saved frame {i} for ID {id} as {file_name}")
                                     
    def save_img(self , id ,dict_data):
        if dict_data:
            file_name = f"{dict_data['label']}_{dict_data['timestamp']}_{dict_data['counter']}.jpg"   
            if (dict_data['label']== 'Unknown'):
                file_path = os.path.join(self.unrecognized_folder, file_name)
            else:
                file_path=os.path.join(self.recognized_folder ,file_name)    
            # cv2.imwrite(file_path, dict_data['frame'])   
            cv2.imwrite(file_path, dict_data['cframe'][-1])
            print(f"[INFO] Saved frame for ID {id} as {file_name}")
            
    def stop(self):
        self.running = False
        self.thread.join()
        with self.lock:
            data = self.data.copy()  # Create a copy of the data to avoid issues while iterating
            for id, item in data.items(): 
                dict_data = self.data.pop(id)
                # self._csave(dict_data['cframe'],id)
                yin = dict_data['y'][0]
                yout = dict_data['y'][-1]
                if yin > yout:
                    print(f"[INFO] ID {id} Person is outgoing, removing from dictionary.")
                    continue
                label,frame  = self.reco.recognize_best_face_frame(frames=dict_data['cframe']) 
                if frame is None:
                    print(f"[INFO] No Face found for ID {id}, skipping save.")
                    continue
                item['label'] = label
                item['recog'] = True
                item['cframe'].append(frame.copy() if frame is not None else None)
                self.save_img(id ,dict_data)
