################################################################
#################### image_matching (2.0.1) ####################
################################################################

from loguru import logger
import numpy as np
import cv2
import itertools

METHODS=["center","center_rec","center_true_rec"]
METHOD=METHODS[2]
dsts=[]

def test_if_crosses(cnts,c_key="center"):
	global dsts
	if len(cnts)==4:
		centers=[]
		for i in range(len(cnts)):
			c=cnts[i]
			center=(int(c["center"][0]), int(c[c_key][1]))
			center=np.array(center)
			centers.append(center)
		
		def get_dists(vec):
			dists=[]
			dists.append(np.linalg.norm(vec[0]-vec[1]))
			dists.append(np.linalg.norm(vec[0]-vec[2]))
			dists.append(np.linalg.norm(vec[2]-vec[3]))
			dists.append(np.linalg.norm(vec[1]-vec[3]))
			return dists,np.array([dists[0]/dists[1],dists[0]/dists[2],dists[0]/dists[3]])

		def get_angle(a,b,c):
			ba = a - b
			bc = c - b
			cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
			angle = np.arccos(cosine_angle)
			return np.degrees(angle)

		def get_angles(vec):
			angels=[]
			angels.append(get_angle(vec[2],vec[0],vec[1]))
			angels.append(get_angle(vec[0],vec[1],vec[3]))
			angels.append(get_angle(vec[1],vec[3],vec[2]))
			angels.append(get_angle(vec[3],vec[2],vec[0]))
			return angels

		_,dists_rel=get_dists(centers)
		angels=get_angles(centers)
		
		#rels_true_vals
		rtv=np.array([0.6739707402391495, 1.1791006435157039, 0.7212493992710091])
		ang=np.array([47.66192794346128, 127.7808757695657, 52.26842599754377, 132.28877028942927])
		
		d_dst=np.linalg.norm(rtv-dists_rel)
		d_ang=np.linalg.norm(angels-ang)
		
		failed=d_dst>0.01 or d_ang>1.05
		dsts.append([d_dst,d_ang])
		return {"success":not failed,"d_dst":d_dst,"d_ang":d_ang}


	return {"success":False}

def get_contour_dict(cnt):
	M = cv2.moments(cnt)
	if M["m00"]<=0:#if contoure has no area
		return None
	#find center and draw in red
	cX = M["m10"] / M["m00"]
	cY = M["m01"] / M["m00"]
	
	#rotated rectangle
	rect = cv2.minAreaRect(cnt)
	box = cv2.boxPoints(rect)
	
	#true rectangle
	x,y,w,h = cv2.boundingRect(cnt)

	c_dict={
			#"contour":cnt,
			"center":np.array([cX,cY]),
			#"rect_box":box,
			"center_rec":np.array([rect[0][0],rect[0][1]]),
			"true_rec":[x,y,w,h],
			"center_true_rec":np.array([x+0.5*w,y+0.5*h])
		}
	return c_dict

def filter_crosses_by_pos(crosses,center_method):
	#assumption that slide is close to be horizontal |* * ⁎ ⁎| we pick top 2 and bottom 2
	s_crosses=sorted(crosses,key=lambda x:x[center_method][1])
	top_crosses=sorted(s_crosses[:2],key=lambda x:x[center_method][0])
	bottom_crosses=sorted(s_crosses[-2:],key=lambda x:x[center_method][0])
	return top_crosses+bottom_crosses#top left, top right, bottom left, bottom right

def get_scale(crosses,tl_br_distance=43566):
	#find the distance between top left and bottom right
	tl_br=np.linalg.norm(crosses[0]["center"]-crosses[3]["center"])
	scale=tl_br/tl_br_distance#px/um
	return scale

def get_cross_kernel(factor=1.5):
	cross_kernel=np.ones((70,70), np.uint8)
	cross_kernel=cross_kernel*-1*factor
	cross_kernel[..., [26+i for i in range(18)]] = 1
	cross_kernel[[26+i for i in range(18)], ...] = 1
	return cross_kernel

def get_crosses(img_path,kernel_factor=1.5):
	global dsts
	dsts=[]
	if type(img_path)==str:
		img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
	else:
		img=img_path.copy()
		img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

	#invert colors
	img = (255-img)
	#apply convelution
	res=cv2.filter2D(img, -1, cv2.flip(get_cross_kernel(factor=kernel_factor), -1), borderType=cv2.BORDER_CONSTANT)
	
	#get only white areas
	shapeMask = cv2.inRange(res, np.array([254]),  np.array([255]))
	# find the contours in the mask
	cnts,_ = cv2.findContours(
		shapeMask, 
		cv2.RETR_EXTERNAL, #get only orphan contours
		cv2.CHAIN_APPROX_SIMPLE  #saves minimal points so we can mean them later
	)
	cnt_dics=[]
	for c in cnts:
		dic=get_contour_dict(c)
		if dic is not None:
			cnt_dics.append(dic)

	#select 4 choose len(cnt_dics)
	good_sets=[]
	sub_sets=list(itertools.combinations(range(len(cnt_dics)), 4))
	for sub_set in sub_sets:
		sub_potential_crosses=[cnt_dics[i] for i in sub_set]
		crosses=filter_crosses_by_pos(sub_potential_crosses,METHOD)
		test_res=test_if_crosses(crosses,c_key=METHOD)
		if test_res["success"]:
			test_res["crosses"]=crosses
			good_sets.append(test_res)
	print(f"factor:{kernel_factor}")
	print(f"min ang:{min(dsts,key=lambda x:x[1])}")
	print(f"min dst:{min(dsts,key=lambda x:x[0])}")
	if len(good_sets)==0:
		return None
	#get best by angles
	min_angl_dst=min(x["d_ang"] for x in good_sets)
	min_angl_dst_dicts = [d for d in good_sets if d["d_ang"] == min_angl_dst]
	#them we can get by d_dst for res
	min_val_dst_res=min(min_angl_dst_dicts,key=lambda x:x["d_dst"])

	return min_val_dst_res["crosses"]

def get_crosses_extensive(img_path):
	for fact in [2.1,2.2,2.3,2.4,2.5,2.9]:
		res=get_crosses(img_path,kernel_factor=fact)
		checked=res is not None
		if checked:
			return res
	return None        

def test_crosses(paths):
	tot=0
	for slide in paths:
		res=get_crosses_extensive(slide)
		checked=res is not None
		if checked:        
			tot+=1
		else:
			print(f"Faild:{slide} ")	
	# print(f"{tot}/{len(paths)}->{100*tot/len(paths):.4f}%")			
	return tot/len(paths)