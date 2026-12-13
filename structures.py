class MaxHeap:
    def __init__(self):
        self.data=[]
    def push(self,item):
        self.data.append(item)
        i=len(self.data)-1
        while i>0:
            p=(i-1)//2
            if self.data[p][0]>=self.data[i][0]:
                break
            self.data[p],self.data[i]=self.data[i],self.data[p]
            i=p
    def pop(self):
        if not self.data:
            raise IndexError("pop from empty heap")
        top=self.data[0]
        last=self.data.pop()
        if self.data:
            self.data[0]=last
            i=0
            while True:
                l=2*i+1
                r=l+1
                m=i
                if l<len(self.data) and self.data[l][0]>self.data[m][0]:
                    m=l
                if r<len(self.data) and self.data[r][0]>self.data[m][0]:
                    m=r
                if m==i:
                    break
                self.data[i],self.data[m]=self.data[m],self.data[i]
                i=m
        return top
    def __len__(self):
        return len(self.data)
